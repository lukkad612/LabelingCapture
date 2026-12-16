"""Independent perspective workspace. All edits are staged until Apply."""
from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QEvent, Signal, QTimer, QSaveFile, QIODevice
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QHeaderView,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QSpinBox, QSplitter,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from shortcuts import DEFAULT_SHORTCUTS
from perspective import perspective_preferences, MODES, MAX_PAIRS, PlaneMap, default_plan, points, validate_plan
from plane_view import PlaneView, marker_color
from rectified_export import projected_region, region_visible, project_annotations, save_rectified


def button(title, callback, *, check=False):
    b = QPushButton(title)
    b.setCheckable(check)
    b.setAutoDefault(False)
    b.clicked.connect(callback)
    return b


def row(*widgets):
    layout = QHBoxLayout()
    layout.setSpacing(6)
    for w in widgets:
        if w is None:
            layout.addStretch()
        else:
            layout.addWidget(QLabel(w) if isinstance(w,str) else w)
    return layout


class PerspectiveDialog(QDialog):
    completed = Signal(str, list)

    def __init__(self, image, plan, pose=None, parent=None, *, target_name="整图", color=None,
                 annotations=None, pose_index=-1, task="detect", classes=None,
                 pose_dims=3, pose_count=0, whole_plan=None, plan_factory=None, preferences=None, shortcuts=None):
        super().__init__(parent)
        self.setWindowTitle("透视校正 · " + target_name)
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint |
                            Qt.WindowType.WindowMinimizeButtonHint)
        self.setSizeGripEnabled(True)
        area = self.screen().availableGeometry()
        self.resize(min(1350,area.width()-40),min(850,area.height()-60))
        self.setStyleSheet("""
          QPushButton {padding: 4px 9px;}
          QPushButton:checked {color: #175cc4; background: #e0edff; border-color: #9cbeee;}
          QPushButton#applyMap {background:#2463c9; color:white; border-color:#2463c9;}
          QPushButton#applyMap:disabled {background:#bdcadd; border-color:#bdcadd;}
          QTableWidget {border:1px solid #dae2ed; background:white; gridline-color:#edf0f5;}
          QHeaderView::section {background:#edf2f9; color:#344864; padding:4px; border:none;}
          QLabel#viewTitle {font-weight:600; color:#233f69;}
        """)
        self.image = image
        self.plan = validate_plan(plan)
        self.pose = deepcopy(pose)
        self.annotations = list(annotations) if annotations is not None else ([pose] if pose else [])
        self.pose_index = pose_index if annotations is not None else (0 if pose else -1)
        self.task = "pose" if pose else task
        self.keys = {**DEFAULT_SHORTCUTS, **(shortcuts or {})}
        prefs = perspective_preferences(preferences)
        scope = prefs["scope"] if prefs["remember_scope"] else "auto"
        self.keep_size = prefs["remember_size"]
        self.output_size = prefs["size"] if self.keep_size else None
        if pose is None and (scope not in ("single", "batch") or not self.annotations):
            self.pose_index = -1
        self.plan_factory = plan_factory
        self.whole_plan = deepcopy(whole_plan) if whole_plan else None
        self.sessions = {}
        self.initial = {self.pose_index: self.snapshot()}
        self.boxes = []
        self.classes = list(classes or ["object"])
        self.pose_dims, self.pose_count = pose_dims, pose_count
        self.crosshair_color = color or QColor("#f3f7ff")
        self.tool = "adjust"
        self.selected = 0
        self.pending = None
        self.model = None
        self.error = ""
        self._before = None
        self._undo = []
        self._redo = []
        self.box_timer = QTimer(self)
        self.box_timer.setSingleShot(True)
        self.box_timer.timeout.connect(self._preview_boxes)
        self.render_timer = QTimer(self)
        self.render_timer.setSingleShot(True)
        self.render_timer.timeout.connect(self._render)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10,8,10,8)
        layout.setSpacing(6)
        self.scope = QComboBox()
        self.scope.addItem("整图校正", "whole")
        if self.annotations:
            self.scope.addItem("单目标校正", "single")
            self.scope.addItem("多目标独立校正", "batch")
        self.scope.setCurrentIndex((2 if scope == "batch" else 1) if self.pose_index >= 0 else 0)
        self.active_scope = self.scope.currentData()
        self.target = QComboBox()
        self.target.setMaximumWidth(200)
        for i, item in enumerate(self.annotations):
            name = self.classes[item.class_id] if 0 <= item.class_id < len(self.classes) else "未知类别"
            self.target.addItem(f"#{i+1}  {name}")
        self.target.setCurrentIndex(max(0, pose_index))
        self.previous = button("上一框", lambda: self.target.setCurrentIndex(self.pose_index-1))
        self.following = button("下一框", lambda: self.target.setCurrentIndex(self.pose_index+1))
        self.show_boxes = QCheckBox("全部目标框")
        self.show_boxes.setChecked(True)
        self.show_boxes.setToolTip("绿色为当前输出目标，橙色虚线只作位置参考。框线不会写入图片。")
        self.show_boxes.toggled.connect(self._preview_boxes)
        self.scope_hint = QLabel()
        self.scope_hint.setWordWrap(True)
        self.scope_hint.setStyleSheet("color:#315b92;")
        scope_row = row("校正范围", self.scope, self.previous, self.target, self.following,
                        self.show_boxes, self.scope_hint)
        scope_row.setStretch(6, 1)
        layout.addLayout(scope_row)
        self.scope.currentIndexChanged.connect(self._switch)
        self.target.currentIndexChanged.connect(self._switch)
        self.mode = QComboBox()
        for key,title in MODES.items():
            self.mode.addItem(title,key)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.dimensions = [QSpinBox(),QSpinBox()]
        for i,spin in enumerate(self.dimensions):
            spin.setRange(2,4096)
            spin.setKeyboardTracking(False)
            spin.setAccessibleName(("输出宽度","输出高度")[i])
            spin.valueChanged.connect(lambda value,i=i:self._resize(i,value))
        self.ratio = QComboBox()
        for title,r in (("自定义",0),("锁定当前",None),("1:1",1.),("4:3",4/3),
                        ("3:4",.75),("16:9",16/9),("9:16",9/16),("2:1",2.),("1:2",.5)):
            self.ratio.addItem(title,r)
        self.lock_ratio = 0.
        self.ratio.currentIndexChanged.connect(self._ratio_changed)
        self.grid = QCheckBox("网格")
        self.loupe = QCheckBox("放大镜")
        for toggle in (self.grid,self.loupe):
            toggle.setChecked(True)
            toggle.toggled.connect(self.redraw)
        self.undo_button = button("撤销",self.undo)
        self.redo_button = button("重做",self.redo)
        layout.addLayout(row("变换方法",self.mode,"输出",self.dimensions[0],"×",self.dimensions[1],
                             self.ratio,self.grid,self.loupe,None,self.undo_button,self.redo_button))
        self.tools = {}
        for key,title in (("adjust","调整控制点"),("pair","成对加点"),("pose","标注关键点")):
            self.tools[key] = button(title,lambda checked=False,k=key:self.set_tool(k),check=True)
        self.tools["pose"].setEnabled(pose is not None)
        if pose is None:
            self.tools["pose"].setToolTip("回到工作台，切换为 pose 并选中目标框后再打开")
        self.delete_btn = button("删除点对",self.remove)
        self.reset_button = button("整图四角",self.reset_full)
        self.reset_button.setToolTip("重置控制点并按原图比例拉正，可撤销")
        self.convert_button = button("控制点转关键点", self.copy_controls)
        self.convert_button.setToolTip("按编号复制有效 S 点，替换当前目标的训练点。校正与训练点之后可分别调整。")
        self.convert_button.setVisible(pose is not None)
        self.tools["pose"].setStyleSheet("QPushButton {color:#145cad;} QPushButton:disabled {color:#98a3af;}")
        layout.addLayout(row(self.tools["adjust"], self.tools["pair"], self.delete_btn,
                             None, self.tools["pose"], self.convert_button, None,self.reset_button,
                             button("读取模板",self.load_template),button("保存模板",self.save_template)))
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#486488;")
        layout.addWidget(self.hint)
        self.zooms = [QLabel(),QLabel()]
        self.views = [PlaneView(self,i) for i in range(2)]
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        for i,view in enumerate(self.views):
            pane = QWidget()
            stack = QVBoxLayout(pane)
            stack.setContentsMargins(0,0,0,0)
            stack.setSpacing(4)
            title = QLabel("校正图" if i else "原图 · "+target_name)
            if not i:
                self.left_title = title
            title.setObjectName("viewTitle")
            self.zooms[i].setText("100%")
            self.zooms[i].setToolTip("相对于适应窗口的缩放倍率")
            stack.addLayout(row(title,None,self.zooms[i],button("适应窗口",view.fit)))
            stack.addWidget(view,1)
            splitter.addWidget(pane)
        splitter.setSizes([600,600])
        layout.addWidget(splitter,1)
        self.views[0].set_pixels(image)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.coords = QLabel()
        status_row = row(self.status,self.coords)
        status_row.setStretch(0,1)
        layout.addLayout(status_row)
        self.table = QTableWidget(0,7)
        self.table.setHorizontalHeaderLabels(["启用","点对","原图 X","原图 Y","校正 X","校正 Y","误差 (px)"])
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(25)
        self.table.setFixedHeight(134 if area.height()>720 else 104)
        self.table.currentCellChanged.connect(self._pick_cell)
        self.table.itemChanged.connect(self._edit_cell)
        layout.addWidget(self.table)
        self.apply_button = button("应用并返回",self.accept)
        self.apply_button.setObjectName("applyMap")
        self.export_button = button("仅导出 PNG",self.export_image)
        self.sample_button = button("导出校正图和标签", self.export_sample)
        self.sample_button.setToolTip("将当前图片中的目标映射到校正图，另存至独立数据集。不会覆盖原图或原标签。")
        self.note = QLabel()
        self.apply_button.setToolTip("返回主界面。按 Ctrl+S 保存原图坐标的标签。")
        self.note.setWordWrap(True)
        footer = row(self.note,self.export_button,self.sample_button,button("取消",self.reject),self.apply_button)
        footer.setStretch(0,1)
        layout.addLayout(footer)
        for key,cmd in (("Ctrl+Z",self.undo),("Ctrl+Y",self.redo)):
            shortcut = QShortcut(QKeySequence(key),self)
            shortcut.activated.connect(cmd)
        delete = QShortcut(QKeySequence(Qt.Key.Key_Delete),self.table)
        delete.setContext(Qt.ShortcutContext.WidgetShortcut)
        delete.setAutoRepeat(False)
        delete.activated.connect(self.remove)
        self._install_shortcuts()
        self._scope_controls()
        self._reload()

    def _install_shortcuts(self):
        actions = {
            "plane_previous": self.previous.click,
            "plane_next": self.following.click,
            "plane_boxes": self.show_boxes.click,
            "plane_copy": self.convert_button.click,
            "plane_export": self.sample_button.click,
            "plane_apply": self.apply_button.click,
        }
        for scope in ("whole", "single", "batch"):
            index = self.scope.findData(scope)
            if index >= 0:
                actions["plane_"+scope] = lambda i=index: self.scope.setCurrentIndex(i)
        self.spin_keys = {}
        for spin in self.dimensions:
            spin.installEventFilter(self)
        for name, action in actions.items():
            shortcut = QShortcut(QKeySequence(self.keys[name]), self)
            sequence = shortcut.key()
            if sequence.count() == 1:
                self.spin_keys[sequence[0].toCombined()] = action
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(lambda fn=action: self._run_shortcut(fn))
        self.scope.setToolTip("\n".join(f"{self.scope.itemText(i)}  {self.keys['plane_'+self.scope.itemData(i)]}"
                                       for i in range(self.scope.count())))
        for widget, name in ((self.previous, "plane_previous"), (self.following, "plane_next"),
                             (self.apply_button, "plane_apply"), (self.convert_button, "plane_copy"),
                             (self.show_boxes, "plane_boxes")):
            widget.setToolTip(f"{widget.toolTip() or widget.text()}  ({self.keys[name]})")

    def eventFilter(self, watched, event):
        # Spin boxes consume printable shortcut keys even when they cannot
        # insert them. Commit an unfinished size before changing targets.
        if event.type() == QEvent.Type.KeyPress and watched in self.dimensions:
            action = self.spin_keys.get(event.keyCombination().toCombined())
            if action and event.text().isalpha() and not event.modifiers():
                if not event.isAutoRepeat():
                    self._run_shortcut(action)
                return True
        return super().eventFilter(watched, event)

    def _run_shortcut(self, action):
        if self.table.state() == QAbstractItemView.State.EditingState or any(v.drag for v in self.views):
            return
        for spin in self.dimensions:
            if spin.hasFocus():
                spin.interpretText()
        action()

    def _with_size(self, plan):
        if self.output_size:
            plan["size"] = self.output_size.copy()
        return plan

    def _target_plan(self, index):
        item = self.annotations[index]
        if item.calibration:
            return validate_plan(item.calibration)
        plan = self.plan_factory(item) if self.plan_factory else default_plan(self.image.shape, item.box)
        return self._with_size(plan)

    def _remember(self):
        key = self.pose_index
        self.sessions[key] = (self.plan, self.pose, self._undo, self._redo)

    def staged_items(self):
        self._remember()
        items = list(self.annotations)
        for i, (_, pose, _, _) in self.sessions.items():
            if i >= 0 and pose is not None:
                items[i] = pose
        return items

    def changes(self):
        items = self.staged_items()
        for i, (plan, pose, _, _) in self.sessions.items():
            if i < 0:
                continue
            if i != self.pose_index and (plan, pose) == self.initial[i]:
                continue
            item = deepcopy(items[i])
            item.calibration = deepcopy(plan)
            item.perspective_source = []
            item.perspective_target = []
            yield i, item

    def _switch(self, *_):
        scope = self.scope.currentData()
        index = -1 if scope == "whole" else self.target.currentIndex()
        if index != self.pose_index:
            try:
                if self.pending is not None or not self.model:
                    raise ValueError("请先完成或取消点对，并修正当前变换。")
                if index not in self.sessions:
                    if index < 0:
                        plan = self.whole_plan or self._with_size(default_plan(self.image.shape))
                    else:
                        plan = self._target_plan(index)
                    pose = deepcopy(self.annotations[index]) if index >= 0 and self.task == "pose" else None
                    self.sessions[index] = (plan, pose, [], [])
                    self.initial[index] = deepcopy((plan, pose))
            except ValueError as exc:
                for combo, value in ((self.scope, self.scope.findData(self.active_scope)),
                                     (self.target, max(0, self.pose_index))):
                    combo.blockSignals(True)
                    combo.setCurrentIndex(value)
                    combo.blockSignals(False)
                QMessageBox.warning(self, "暂不能切换", str(exc))
                return
            self._remember()
            self.pose_index = index
            self.plan, self.pose, self._undo, self._redo = self.sessions[index]
            self._before = None
            self._reload()
            for view in self.views:
                view.fit()
        self.active_scope = scope
        self._scope_controls()
        self.redraw()

    def _scope_controls(self):
        i = self.pose_index
        batch = self.active_scope == "batch"
        self.target.setEnabled(i >= 0)
        self.previous.setEnabled(i > 0)
        self.following.setEnabled(0 <= i < len(self.annotations)-1)
        self.tools["pose"].setEnabled(self.pose is not None)
        self.tools["pose"].setToolTip("编辑当前目标的关键点" if self.pose else "请在姿态任务中选择单目标或多目标模式")
        self.convert_button.setVisible(self.pose is not None)
        self.sample_button.setText("批量导出图和标签" if batch else "导出校正图和标签")
        self.export_button.setText("仅导出当前 PNG" if batch else "仅导出 PNG")
        description = {"whole":"所有目标共用一张校正图", "single":"只写当前目标的标签",
                       "batch":"逐框调整，每框一图一标签"}[self.active_scope]
        self.sample_button.setToolTip(f"{description}  ({self.keys['plane_export']})")
        if i >= 0 and len(self.annotations)>1:
            description = f"{self.keys['plane_previous']} / {self.keys['plane_next']} 切换目标　{description}"
        self.scope_hint.setText(description)
        self.left_title.setText("原图 · " + ("整图" if i < 0 else f"目标 {i+1}"))
        self.setWindowTitle("透视校正 · " + self.scope.currentText())

    def _preview_boxes(self):
        self.box_timer.stop()
        self.boxes = []
        if self.model and self.show_boxes.isChecked():
            for i, item in enumerate(self.annotations):
                try:
                    region = projected_region(self.model, self.image.shape, item, self.task, i+1)
                except (ValueError, cv2.error):
                    continue
                if region:
                    self.boxes.append((i, region))
        self.views[1].update()
        self._update_note()

    @property
    def quick(self):
        return self.plan["mode"] in ("rect","free")

    def snapshot(self):
        return deepcopy((self.plan,self.pose))

    def begin_change(self):
        self._before = self.snapshot()

    def finish_change(self):
        if self.render_timer.isActive():
            self.render_timer.stop()
            self._render()
        before,self._before = self._before,None
        if before is not None and self.keep_size and before[0]["size"] != self.plan["size"]:
            self.output_size = self.plan["size"].copy()
        if before is not None and before != (self.plan,self.pose):
            self._undo.append(before)
            del self._undo[:-50]
            self._redo.clear()
        self.undo_button.setEnabled(bool(self._undo))
        self.redo_button.setEnabled(bool(self._redo))

    def _restore(self,stack,other):
        if self.pending is not None:
            self.set_tool("adjust")
        elif stack:
            editing_pose = self.tool=="pose"
            other.append(self.snapshot())
            old_size = self.plan["size"]
            self.plan,self.pose = stack.pop()
            if self.keep_size and self.plan["size"] != old_size:
                self.output_size = self.plan["size"].copy()
            self._reload()
            if editing_pose:
                self.set_tool("pose")

    def undo(self):
        self._restore(self._undo,self._redo)

    def redo(self):
        self._restore(self._redo,self._undo)

    def _reload(self):
        for widget,value in zip(self.dimensions,self.plan["size"]):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        self.mode.blockSignals(True)
        self.mode.setCurrentIndex(self.mode.findData(self.plan["mode"]))
        self.mode.blockSignals(False)
        self.ratio.setCurrentIndex(0)
        self.set_tool("adjust")
        self.recalculate()
        self.finish_change()

    def _mode_changed(self):
        self.begin_change()
        self.plan["mode"] = self.mode.currentData()
        self.set_tool("adjust")
        self.recalculate()
        self.finish_change()

    def _ratio_changed(self):
        w,h = self.plan["size"]
        self.lock_ratio = w/h if self.ratio.currentData() is None else self.ratio.currentData()
        if self.lock_ratio:
            self._resize(0,w)

    def _resize(self,index,value):
        self.begin_change()
        size = self.plan["size"]
        size[index] = value
        if self.lock_ratio:
            factor = self.lock_ratio if index else 1/self.lock_ratio
            other = min(4096,max(2,round(value*factor)))
            size[1-index] = other
            if value*factor>4096 or value*factor<2:
                size[index] = round(other/factor)
        for spin,v in zip(self.dimensions,size):
            spin.blockSignals(True)
            spin.setValue(v)
            spin.blockSignals(False)
        self.recalculate()
        self.finish_change()

    def reset_full(self):
        self.begin_change()
        self.plan = default_plan(self.image.shape)
        self._reload()
        for view in self.views:
            view.fit()

    def set_tool(self,tool):
        if tool=="pose" and self.pose is None or tool=="pair" and self.quick:
            return
        self.tool = tool
        self.selected = -1 if tool=="pose" else 0
        self.pending = None
        for k,b in self.tools.items():
            b.setChecked(tool==k)
        self.tools["pair"].setEnabled(not self.quick and len(self.plan["src"])<MAX_PAIRS)
        self.delete_btn.setText("清除关键点" if tool=="pose" else "删除点对")
        self.delete_btn.setEnabled(tool=="pose" or not self.quick and len(self.plan["src"])>4)
        self.table.setVisible(tool!="pose")
        self._hint()
        self.redraw()

    def _hint(self):
        if self.tool=="pair":
            text = ("请在右图点选对应位置，右键取消配对。" if self.pending is not None else
                    "先点左图，再点右图。可连续添加对应点，右键结束。")
        elif self.tool=="pose":
            text = "两侧均可点击加点、拖动改点。Delete 清空选中点并保留编号，标签使用原图坐标。"
        else:
            text = {
                "rect":"拖动左图四角拉正，右侧锁定矩形。可双击表格微调坐标。",
                "free":"两侧均可拖动四角，按左上、右上、右下、左下对应。",
                "fit":"至少启用四对点。红色标出拟合排除的点，可在表格中停用。",
                "mesh":"网格内分区校正。请保持各三角形方向一致，网格外无法反算。",
            }[self.plan["mode"]]
        self.hint.setText(text+"　滚轮缩放 · 中键平移 · 方向键微调")
        self.apply_button.setEnabled(self.model is not None and self.pending is None)
        self.export_button.setEnabled(self.apply_button.isEnabled())
        self.sample_button.setEnabled(self.apply_button.isEnabled() and bool(self.annotations))
        self.convert_button.setEnabled(self.apply_button.isEnabled() and self.pose is not None)
        self._update_note()

    def _update_note(self):
        visible = len(self.boxes)
        info = f"可见 {visible}/{len(self.annotations)} 框" if self.show_boxes.isChecked() else "框预览已关"
        if self.pose_index >= 0:
            info += " · 绿框输出，橙框仅参考"
        if self.pose is not None:
            info += f" · {len(self.pose.keypoints)} 点 " + ("XY" if self.pose_dims == 2 else "XYV")
        self.note.setText(info if self.model else "请检查变换参数")

    def copy_controls(self):
        if self.pose is None or not self.model or self.pending is not None:
            return
        ids = sorted(self.model.inliers)
        if self.pose.keypoints:
            result = QMessageBox.question(
                self, "替换当前目标的训练点",
                f"按 S 点编号复制 {len(ids)} 个有效控制点，替换已有的 {len(self.pose.keypoints)} 个训练点？可撤销。",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if result != QMessageBox.StandardButton.Yes:
                return
        self.begin_change()
        self.pose.keypoints = [tuple(map(float, self.model.src[i])) for i in ids]
        self.pose.keypoint_visibility = [2] * len(ids)
        self.finish_change()
        self.set_tool("pose")
        self.status.setText(f"已复制 {len(ids)} 点，后续调整控制点不会移动训练点。")

    def _export_jobs(self, progress=None):
        from storage import encode_yolo_labels
        from label_schema import validate_pose

        items = self.staged_items()
        batch = self.active_scope == "batch"
        jobs, warnings, defaults = [], [], []
        targets = range(len(items)) if batch else [self.pose_index]
        for index in targets:
            if progress is not None:
                progress.setValue(index)
                if progress.wasCanceled():
                    return [], []
            try:
                if index in self.sessions:
                    plan = self.sessions[index][0]
                else:
                    plan = self._target_plan(index)
                if index >= 0:
                    item = items[index]
                    if not item.calibration and not item.perspective_source and (
                            index not in self.initial or plan == self.initial[index][0]):
                        defaults.append(f"#{index+1}")
                model = PlaneMap(plan, self.image.shape)
                labels, ids, others = [], [], []
                for i, item in enumerate(items):
                    if index >= 0 and index != i:
                        # A neighbouring object may still appear in this crop.
                        try:
                            visible = region_visible(model, self.image.shape, item, self.task)
                        except (ValueError, cv2.error):
                            warnings.append(f"#{index+1} 图中无法检查相邻目标 #{i+1}。")
                            continue
                        if visible:
                            others.append(f"#{i+1}")
                        continue
                    try:
                        rows, _, hidden = project_annotations(
                            model, self.image.shape, [item], self.task, self.pose_dims, self.pose_count,
                            allow_empty=True, first_index=i+1)
                        if not rows:
                            warnings.append(f"#{i+1} 在校正范围外，将跳过。")
                            continue
                        if not 0 <= item.class_id < len(self.classes):
                            raise ValueError("类别编号不在当前类别列表内")
                        encode_yolo_labels(rows, self.task, *model.size, self.pose_dims)
                    except ValueError as exc:
                        raise ValueError(f"#{i+1} · {exc}") from None
                    if hidden:
                        warnings.append(f"#{i+1} 有 {hidden} 个越界关键点，将标为不可见。")
                    labels.extend(rows)
                    ids.append(i+1)
                if others:
                    warnings.append(f"#{index+1} 图中还可见 {'、'.join(others)}，本张只标注 #{index+1}。")
                if labels:
                    if self.task == "pose":
                        validate_pose(labels, self.pose_dims, self.pose_count)
                    jobs.append((plan, labels, ids))
            except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                if not batch:
                    raise
                warnings.append(f"跳过 #{index+1} · {exc}")
        if defaults and batch:
            warnings.insert(0, "未单独调整，沿用初始范围：" + "、".join(defaults))
        if self.active_scope == "single" and len(items) > 1:
            excluded = [f"#{i+1}" for i in range(len(items)) if i != self.pose_index]
            warnings.insert(0, "单目标模式不导出 " + "、".join(excluded))
        return jobs, warnings

    def export_sample(self):
        if not self.model or self.pending is not None:
            return
        written = []
        try:
            if self.active_scope == "batch" and len(self.annotations) > 5:
                from PySide6.QtWidgets import QProgressDialog
                progress = QProgressDialog("正在检查各目标的校正范围…", "取消", 0, len(self.annotations), self)
                progress.setWindowTitle("导出前检查")
                progress.setWindowModality(Qt.WindowModality.WindowModal)
                progress.setMinimumDuration(350)
                try:
                    jobs, warnings = self._export_jobs(progress)
                    if progress.wasCanceled():
                        return
                finally:
                    progress.close()
                    progress.deleteLater()
            else:
                jobs, warnings = self._export_jobs()
            if not jobs:
                raise ValueError("没有可导出的目标。\n" + "\n".join(warnings))
            kept = [f"#{i}" for _, _, ids in jobs for i in ids]
            summary = (f"{self.scope.currentText()} · {len(jobs)} 张图片 · 保留 {len(kept)}/{len(self.annotations)} 个目标"
                       + "\n输出目标 " + "、".join(kept))
            if warnings or self.active_scope == "batch" or len(self.annotations) > 1:
                report = QMessageBox(self)
                report.setWindowTitle("导出前检查")
                report.setIcon(QMessageBox.Icon.Warning if warnings else QMessageBox.Icon.Information)
                report.setText(summary.splitlines()[0])
                lines = [summary.splitlines()[1], *warnings]
                detail = "\n".join(lines)
                if len(detail) > 450 or len(lines) > 9:
                    report.setDetailedText(detail)
                    detail = "\n".join(warnings[:5])[:330] + "\n请展开详细信息核对完整清单。"
                report.setInformativeText(detail + "\n\n继续导出？")
                report.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                report.setDefaultButton(QMessageBox.StandardButton.No)
                if report.exec() != QMessageBox.StandardButton.Yes:
                    return
            directory = QFileDialog.getExistingDirectory(self, "选择导出位置 · 自动新建 rectified_ 任务目录")
            if not directory:
                return
            for plan, labels, ids in jobs:
                model = PlaneMap(plan, self.image.shape)
                folder, sample = save_rectified(Path(directory), self.image, model, labels,
                                                self.task, self.classes, self.pose_dims)
                written.append(f"{folder.name}/{sample}  ←  " + "、".join(f"#{i}" for i in ids))
        except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            partial = f"已写入 {len(written)} 张。\n" if written else ""
            QMessageBox.warning(self, "校正导出未完成", partial + str(exc))
            return
        self.completed.emit(self.active_scope, self.plan["size"])
        self.status.setText(f"已导出 {len(written)} 张图片 · {len(kept)} 个目标")
        QMessageBox.information(self, "校正样本已导出",
            f"{self.status.text()}\n{directory}\n" + "\n".join(written[:6]) +
            ("\n…" if len(written)>6 else "") + "\n图片和同名标签分别位于 images 和 labels。原图标注未写入。")

    def recalculate(self,dragging=False):
        self.spans = (np.array(self.image.shape[1::-1])-1,np.array(self.plan["size"])-1)
        self.pairs = points(self.plan,self.image.shape)
        self.model = None
        if not dragging:
            self.render_timer.stop()
        try:
            self.model = PlaneMap(self.plan,self.image.shape)
            self.error = ""
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            self.error = str(exc).splitlines()[0][:110]
        if self.model:
            if dragging:
                if not self.render_timer.isActive():
                    self.render_timer.start(32)
            else:
                self._render()
        else:
            self.render_timer.stop()
        self._hint()
        self._status()
        self._table()
        self.redraw()

    def _render(self):
        if self.model:
            self.views[1].set_pixels(self.model.warp(self.image,preview=True))
            if self._before is not None and len(self.annotations) > 8:
                self.boxes = []
                self.box_timer.start(90)
            else:
                self._preview_boxes()

    def _status(self):
        self.status.setStyleSheet("color:#ae372a;" if self.error else "color:#215f56;")
        if self.error:
            self.status.setText(self.error+"  ·  预览暂停")
        elif self.model.faces:
            self.status.setText(f"{len(self.model.ids)} 对点 · {len(self.model.faces)} 个三角形")
        else:
            errors = [self.model.errors[i] for i in self.model.inliers]
            self.status.setText(f"有效 {len(errors)}/{len(self.model.ids)} 对 · 平均误差 {np.mean(errors):.2f} px")

    def redraw(self):
        self._update_note()
        for view in self.views:
            view.update()

    def _table(self):
        table = self.table
        table.blockSignals(True)
        count = len(self.pairs[0])
        table.setRowCount(count)
        for i in range(count):
            enabled = self.quick or self.plan["enabled"][i]
            err = "—"
            bad = False
            if self.model and enabled:
                bad = i not in self.model.inliers
                err = "分区" if self.model.faces else f"{self.model.errors[i]:.2f}"
                if bad:
                    err += "  排除"
            data = ["固定" if self.quick else "",f"S{i+1} / T{i+1}",*(f"{v:.2f}" for p in self.pairs for v in p[i]),err]
            for j,value in enumerate(data):
                item = QTableWidgetItem(value)
                flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                if j==0 and not self.quick:
                    flags |= Qt.ItemFlag.ItemIsUserCheckable
                    item.setCheckState(Qt.CheckState.Checked if enabled else Qt.CheckState.Unchecked)
                if j in (2,3) or j in (4,5) and self.plan["mode"]!="rect":
                    flags |= Qt.ItemFlag.ItemIsEditable
                item.setFlags(flags)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if j==1:
                    item.setBackground(marker_color(i).lighter(144))
                if bad or not enabled:
                    item.setForeground(QColor("#c33630" if bad else "#8996a8"))
                table.setItem(i,j,item)
        if 0<=self.selected<count and self.tool!="pose":
            table.selectRow(self.selected)
        table.blockSignals(False)

    def _pick_cell(self,i,j,*_):
        if i>=0 and self.tool!="pose":
            self.selected = i
            self.redraw()

    def _edit_cell(self,item):
        i,j = item.row(),item.column()
        self.begin_change()
        if j==0:
            self.plan["enabled"][i] = item.checkState()==Qt.CheckState.Checked
        elif 2<=j<=5:
            side,axis = divmod(j-2,2)
            try:
                value = float(item.text()) / self.spans[side][axis]
                if not 0<=value<=1:
                    raise ValueError()
            except ValueError:
                self._table()
                self.status.setText("请输入图像范围内的坐标。")
                self.finish_change()
                return
            self.plan[("src","dst")[side]][i][axis] = float(value)
        self.recalculate()
        self.finish_change()

    def select(self,i):
        self.selected = i
        if self.tool!="pose":
            self.table.blockSignals(True)
            self.table.selectRow(i)
            self.table.blockSignals(False)
        self.redraw()

    def can_move(self,side):
        return self.tool=="pose" or not side or self.plan["mode"]!="rect"

    def inside(self,side,point):
        return point is not None and all(-1e-5<=v<=limit+1e-5 for v,limit in zip(point,self.spans[side]))

    def aim(self,side,point):
        mapped = self.model.map(point,reverse=bool(side)) if self.model and point is not None else None
        self.views[side].cross = point
        self.views[1-side].cross = mapped if self.inside(1-side,mapped) else None
        def fmt(p):
            return f"{p[0]:.1f}, {p[1]:.1f}" if p is not None else "—"
        self.coords.setText("原图 "+fmt(self.views[0].cross)+"　校正 "+fmt(self.views[1].cross) if point is not None else "")
        self.redraw()

    def pair_click(self,side,point):
        if not side:
            self.pending = point
        elif self.pending is not None:
            self.begin_change()
            for key,p,span in zip(("src","dst"),(self.pending,point),self.spans):
                self.plan[key].append((np.array(p)/span).tolist())
            self.plan["enabled"].append(True)
            self.selected = len(self.plan["src"])-1
            self.pending = None
            self.delete_btn.setEnabled(True)
            if len(self.plan["src"])>=MAX_PAIRS:
                self.set_tool("adjust")
            self.recalculate()
            self.finish_change()
        self._hint()
        self.redraw()

    def pose_points(self,side):
        keys = self.pose.keypoints
        if not side:
            return keys
        return [self.model.map(p) if self.model and p is not None else None for p in keys]

    def _original(self,side,p):
        if not self.model:
            return None
        source = self.model.map(p,True) if side else p
        if not self.inside(0,source) or self.model.faces and self.model.map(source) is None:
            self.status.setText("该位置超出原图或有效网格，未写入关键点。")
            return None
        return tuple(map(float,np.clip(source,0,self.spans[0])))

    def add_key(self,side,point):
        p = self._original(side,point)
        if p is None:
            return
        self.begin_change()
        keys = self.pose.keypoints
        if self.selected < 0 and None in keys:
            self.selected = keys.index(None)
        if 0<=self.selected<len(keys) and keys[self.selected] is None:
            keys[self.selected] = p
            if self.selected<len(self.pose.keypoint_visibility):
                self.pose.keypoint_visibility[self.selected] = 2
        else:
            self.selected = len(keys)
            keys.append(p)
        self.finish_change()
        self._status()
        self.redraw()

    def move_selected(self,side,point):
        if self.selected<0 or not self.can_move(side):
            return
        if self.tool=="pose":
            p = self._original(side,point)
            if p is not None:
                self.pose.keypoints[self.selected] = p
                self._status()
                self.redraw()
        else:
            self.plan[("src","dst")[side]][self.selected] = (np.array(point)/self.spans[side]).tolist()
            self.recalculate(dragging=True)

    def nudge(self,side,delta):
        if self.selected<0 or self.tool=="pair" or not self.can_move(side):
            return
        p = self.views[side].candidates()[self.selected]
        if p is not None:
            self.begin_change()
            point = np.clip(p+delta,0,self.spans[side])
            self.move_selected(side,point)
            self.aim(side,point)
            self.finish_change()

    def remove(self):
        i = self.selected
        if i<0:
            return
        self.begin_change()
        if self.tool=="pose":
            self.pose.keypoints[i] = None
            self.status.setText(f"P{i+1} 已清空，下一次点击将补回该点。")
        elif not self.quick and len(self.plan["src"])>4:
            for k in ("src","dst","enabled"):
                self.plan[k].pop(i)
            self.set_tool("adjust")
            self.recalculate()
        self.finish_change()
        self.redraw()

    def load_template(self):
        path,_ = QFileDialog.getOpenFileName(self,"读取透视模板","","透视模板 (*.json)")
        if not path:
            return
        try:
            data = validate_plan(json.loads(Path(path).read_text(encoding="utf-8-sig")))
            PlaneMap(data,self.image.shape)
        except (OSError,ValueError,cv2.error,np.linalg.LinAlgError) as exc:
            QMessageBox.warning(self,"模板不可用",str(exc))
            return
        self.begin_change()
        self.plan = data
        self._reload()

    def _write(self,filename,filters,encode):
        if not self.model or self.pending is not None:
            self.status.setText("请先完成有效的透视校正。")
            return
        path,_ = QFileDialog.getSaveFileName(self,"另存为",filename,filters)
        if not path:
            return
        if Path(path).suffix.lower()!=Path(filename).suffix:
            QMessageBox.warning(self,"格式错误","请选择 "+Path(filename).suffix+" 文件。")
            return
        try:
            data = encode()
            f = QSaveFile(path)
            if not f.open(QIODevice.OpenModeFlag.WriteOnly) or f.write(data)!=len(data) or not f.commit():
                raise OSError(f.errorString())
        except (OSError,ValueError,cv2.error) as exc:
            QMessageBox.warning(self,"写入失败",str(exc))
            return
        self.status.setText("已保存 "+Path(path).name)
        return True

    def save_template(self):
        self._write("perspective.json","透视模板 (*.json)",
                    lambda:json.dumps(self.plan,indent=2).encode("utf8"))

    def export_image(self):
        def encode():
            rgb = self.model.warp(self.image)
            ok,data = cv2.imencode(".png",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            if not ok:
                raise ValueError("图片编码失败")
            return data.tobytes()
        if self._write("rectified.png","校正图片 (*.png)",encode):
            self.completed.emit(self.active_scope, self.plan["size"])

    def accept(self):
        if self.model and self.pending is None:
            self.completed.emit(self.active_scope, self.plan["size"])
            super().accept()
