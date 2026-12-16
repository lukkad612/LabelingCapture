from __future__ import annotations

from pathlib import Path

from shortcuts import DEFAULT_SHORTCUTS, SHORTCUTS, PLANE_SHORTCUTS, validate_shortcuts
from perspective import perspective_preferences
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QGroupBox,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import Qt


class SettingsDialog(QDialog):
    def __init__(self, settings: dict, app_dir: Path, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("LabelingCapture - 设置")
        self.setMinimumSize(560, 420)
        self.resize(720, min(624, self.screen().availableGeometry().height()-70))
        self.setStyleSheet("""
            QTabWidget::pane {border:1px solid #d6e0ec; background:white;}
            QTabBar::tab {padding:8px 14px; color:#44536b; background:#eef2f7;}
            QTabBar::tab:selected {background:white; color:#175bc6; border-top:2px solid #2769cf;}
            QScrollArea, QWidget#settingsPage {border:0; background:white;}
            QLabel#help {color:#51647e; padding:4px 0px;}
            QPushButton#saveSettings {background:#2262c6; color:white; padding:6px 22px;}
        """)
        self._app_dir = app_dir
        self.hotkey_edit = QLineEdit(settings["hotkey"])
        shortcut_defaults = DEFAULT_SHORTCUTS
        configured_shortcuts = settings.get("shortcuts", shortcut_defaults)
        self.shortcut_edits: dict[str, QLineEdit] = {}
        for name, (label, _default) in SHORTCUTS.items():
            edit = QLineEdit(configured_shortcuts.get(name, shortcut_defaults[name]))
            self.shortcut_edits[name] = edit
        self.dataset_edit = QLineEdit(settings["dataset_dir"])
        browse_button = QPushButton("浏览…")
        browse_button.clicked.connect(self._browse_dataset)
        dataset_row = QHBoxLayout()
        dataset_row.addWidget(self.dataset_edit)
        dataset_row.addWidget(browse_button)

        self.continuous_check = QCheckBox("保存后继续截图")
        self.continuous_check.setChecked(settings["continuous_capture"])

        self.magnifier_zoom = QDoubleSpinBox()
        self.magnifier_zoom.setRange(2.0, 8.0)
        self.magnifier_zoom.setSingleStep(0.5)
        self.magnifier_zoom.setSuffix("×")
        self.magnifier_zoom.setValue(float(settings.get("magnifier_zoom", 3.0)))
        self.crosshair_color = self._make_rgb_controls(
            settings.get("crosshair_color", [230, 235, 240])
        )
        self.box_color = self._make_rgb_controls(
            settings.get("box_color", [50, 220, 110])
        )
        self.magic_wand_tolerance = QSpinBox()
        self.magic_wand_tolerance.setRange(0, 255)
        self.magic_wand_tolerance.setValue(settings.get("magic_wand_tolerance", 20))
        self.model_path_edit = QLineEdit(settings.get("model_path", ""))
        model_browse = QPushButton("浏览…")
        model_browse.clicked.connect(self._browse_model)
        model_row = QHBoxLayout()
        model_row.addWidget(self.model_path_edit)
        model_row.addWidget(model_browse)
        configured_models = settings.get(
            "model_paths",
            {
                "detect": "models/detect/YOLO11n.pt",
                "pose": "models/pose/yolo11n-pose.pt",
                "segment": "models/segment/yolo11n-seg.pt",
            },
        )
        self.model_path_edits: dict[str, QLineEdit] = {}
        model_group = QGroupBox("按标注模式选择预标注模型")
        model_form = QFormLayout(model_group)
        for task in ("detect", "pose", "segment"):
            path_edit = QLineEdit(configured_models.get(task, ""))
            browse = QPushButton("浏览…")
            browse.clicked.connect(
                lambda _checked=False, selected_task=task: self._browse_task_model(
                    selected_task
                )
            )
            row = QHBoxLayout()
            row.addWidget(path_edit)
            row.addWidget(browse)
            model_form.addRow(task, row)
            self.model_path_edits[task] = path_edit
        self.max_models = QSpinBox()
        self.max_models.setRange(1, 1000)
        self.max_models.setValue(settings.get("max_models", 5))
        self.model_dir = settings.get("model_dir", "models")
        self.last_task = settings.get("last_task", "detect")
        self.perspective_source_points = self._make_point_controls(
            settings.get(
                "perspective_source_points",
                [[0, 0], [1, 0], [1, 1], [0, 1]],
            )
        )
        self.perspective_target_points = self._make_point_controls(
            settings.get(
                "perspective_target_points",
                [[0, 0], [1, 0], [1, 1], [0, 1]],
            )
        )

        self.class_list = QListWidget()
        self.class_list.addItems(settings["classes"])
        add_button = QPushButton("新增")
        edit_button = QPushButton("重命名")
        remove_button = QPushButton("删除")
        add_button.clicked.connect(self._add_class)
        edit_button.clicked.connect(self._edit_class)
        remove_button.clicked.connect(self._remove_class)
        class_buttons = QHBoxLayout()
        class_buttons.addWidget(add_button)
        class_buttons.addWidget(edit_button)
        class_buttons.addWidget(remove_button)

        self.tabs = QTabWidget()
        general = self._page(self.tabs, "采集与标注")
        capture = QGroupBox("截图与数据集")
        form = QFormLayout(capture)
        form.addRow("数据集目录", dataset_row)
        form.addRow("", self.continuous_check)
        general.addWidget(capture)
        display = QGroupBox("标注画布")
        form = QFormLayout(display)
        form.addRow("标注放大镜倍率", self.magnifier_zoom)
        form.addRow("辅助十字 RGB", self._rgb_row(self.crosshair_color))
        form.addRow("标注框 RGB", self._rgb_row(self.box_color))
        form.addRow("魔棒颜色容差", self.magic_wand_tolerance)
        general.addWidget(display)
        general.addStretch()
        classes = self._page(self.tabs, "类别")
        classes.addWidget(self._help("列表顺序决定 YOLO 类别编号，从 0 开始。"))
        classes.addWidget(self.class_list, 1)
        classes.addLayout(class_buttons)
        models = self._page(self.tabs, "模型")
        form = QFormLayout()
        form.addRow("预标注模型", model_row)
        form.addRow("最多保存模型数", self.max_models)
        models.addLayout(form)
        models.addWidget(model_group)
        models.addStretch()

        plane = self._page(self.tabs, "透视校正")
        self.preferences = perspective_preferences(settings.get("perspective_preferences"))
        memory = QGroupBox("完成校正后")
        options = QVBoxLayout(memory)
        self.keep_scope = QCheckBox("记住校正范围（整图、单目标或多目标独立校正）")
        self.keep_size = QCheckBox("新目标和新图片沿用上次输出的宽度和高度")
        self.keep_scope.setChecked(self.preferences["remember_scope"])
        self.keep_size.setChecked(self.preferences["remember_size"])
        options.addWidget(self.keep_scope)
        options.addWidget(self.keep_size)
        self.saved_info = self._help("")
        reset = QPushButton("清除记忆")
        reset.clicked.connect(self._clear_memory)
        saved = QHBoxLayout()
        saved.addWidget(self.saved_info, 1)
        saved.addWidget(reset)
        options.addLayout(saved)
        self._show_memory()
        plane.addWidget(memory)
        plane.addWidget(self._help("应用或导出成功后记住设置。已有校正参数和手动读取的模板优先。"))
        plane.addWidget(self._make_perspective_defaults_group())
        plane.addStretch()

        self.key_tabs = QTabWidget()
        self.tabs.addTab(self.key_tabs, "快捷键")
        groups = {"工作台": [], "画布微调": [], "类别": [], "透视校正": []}
        for key in SHORTCUTS:
            if key in PLANE_SHORTCUTS:
                group = "透视校正"
            elif key.startswith("move_") or key in ("brush", "eraser", "magic_wand"):
                group = "画布微调"
            elif key.startswith("class_"):
                group = "类别"
            else:
                group = "工作台"
            groups[group].append(key)
        for title, keys in groups.items():
            page = self._page(self.key_tabs, title)
            form = QFormLayout()
            if title == "工作台":
                form.addRow("全局截图热键", self.hotkey_edit)
                page.addWidget(self._help("全局热键示例 <ctrl>+<alt>+a。其他按键使用 Qt 格式，如 Ctrl+S。"))
            elif title == "透视校正":
                page.addWidget(self._help("仅在校正窗口生效，可和工作台重复。整图模式下不切换目标。"))
            for name in keys:
                form.addRow(SHORTCUTS[name][0], self.shortcut_edits[name])
            page.addLayout(form)
            if title == "透视校正":
                page.addWidget(self._help("固定操作　Ctrl+Z / Y 撤销与重做，方向键微调，Shift 加速，Delete 删除选中点，Esc 取消。"))
            page.addStretch()
        save_button = QPushButton("保存")
        save_button.setObjectName("saveSettings")
        cancel_button = QPushButton("取消")
        save_button.clicked.connect(self.accept)
        cancel_button.clicked.connect(self.reject)
        footer = QHBoxLayout()
        footer.addStretch(1)
        footer.addWidget(save_button)
        footer.addWidget(cancel_button)

        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs, 1)
        layout.addLayout(footer)

    def values(self) -> dict:
        dataset_dir = self.dataset_edit.text().strip()
        hotkey = self.hotkey_edit.text().strip().lower()
        classes = [
            self.class_list.item(index).text().strip()
            for index in range(self.class_list.count())
        ]
        if not dataset_dir:
            raise ValueError("数据集目录不能为空")
        if not hotkey:
            raise ValueError("全局热键不能为空")
        shortcuts = validate_shortcuts({key: edit.text() for key, edit in self.shortcut_edits.items()})
        if not classes or any(not name for name in classes):
            raise ValueError("至少需要一个非空类别")
        if len(set(classes)) != len(classes):
            raise ValueError("类别名称不能重复")
        return {
            "hotkey": hotkey,
            "shortcuts": shortcuts,
            "perspective_preferences": {**self.preferences,
                "remember_scope": self.keep_scope.isChecked(), "remember_size": self.keep_size.isChecked()},
            "dataset_dir": dataset_dir,
            "continuous_capture": self.continuous_check.isChecked(),
            "classes": classes,
            "magnifier_zoom": self.magnifier_zoom.value(),
            "crosshair_color": [spin.value() for spin in self.crosshair_color],
            "box_color": [spin.value() for spin in self.box_color],
            "magic_wand_tolerance": self.magic_wand_tolerance.value(),
            "model_path": self.model_path_edit.text().strip(),
            "model_paths": {
                task: control.text().strip()
                for task, control in self.model_path_edits.items()
            },
            "max_models": self.max_models.value(),
            "model_dir": self.model_dir,
            "perspective_source_points": [
                [control.value() for control in row]
                for row in self.perspective_source_points
            ],
            "perspective_target_points": [
                [control.value() for control in row]
                for row in self.perspective_target_points
            ],
            "last_task": self.last_task,
        }

    @staticmethod
    def _make_rgb_controls(color: list[int]) -> list[QSpinBox]:
        controls = []
        for value in color:
            spin = QSpinBox()
            spin.setRange(0, 255)
            spin.setValue(value)
            controls.append(spin)
        return controls

    @staticmethod
    def _rgb_row(controls: list[QSpinBox]) -> QHBoxLayout:
        row = QHBoxLayout()
        for channel, control in zip(("R", "G", "B"), controls):
            row.addWidget(QLabel(channel))
            row.addWidget(control)
        row.addStretch(1)
        return row

    @staticmethod
    def _page(tabs, title):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content.setObjectName("settingsPage")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)
        scroll.setWidget(content)
        tabs.addTab(scroll, title)
        return layout

    @staticmethod
    def _help(text):
        hint = QLabel(text)
        hint.setObjectName("help")
        hint.setWordWrap(True)
        return hint

    def _clear_memory(self):
        self.preferences.update(scope="auto", size=None)
        self._show_memory()

    def _show_memory(self):
        size = self.preferences["size"]
        dimensions = "自动尺寸" if not size else f"{size[0]} × {size[1]} px"
        scope = {"whole":"整图", "single":"单目标", "batch":"多目标独立", "auto":"自动选择"}
        self.saved_info.setText(f"当前记忆　{scope[self.preferences['scope']]}  ·  {dimensions}")

    def _browse_dataset(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, "选择数据集目录", str(self._resolved_dataset())
        )
        if selected:
            try:
                self.dataset_edit.setText(
                    str(Path(selected).resolve().relative_to(self._app_dir.resolve()))
                )
            except ValueError:
                self.dataset_edit.setText(selected)

    def _resolved_dataset(self) -> Path:
        path = Path(self.dataset_edit.text().strip())
        return path if path.is_absolute() else self._app_dir / path

    def _browse_model(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "选择 YOLO 权重",
            self.model_path_edit.text(),
            "YOLO 权重 (*.pt)",
        )
        if selected:
            self.model_path_edit.setText(selected)

    def _browse_task_model(self, task: str) -> None:
        control = self.model_path_edits[task]
        selected, _ = QFileDialog.getOpenFileName(
            self,
            f"选择 {task} 模型权重",
            control.text(),
            "YOLO 权重 (*.pt)",
        )
        if selected:
            control.setText(selected)

    @staticmethod
    def _make_point_controls(points: list[list[float]]) -> list[list[QDoubleSpinBox]]:
        rows: list[list[QDoubleSpinBox]] = []
        for point in points:
            row = []
            for value in point:
                control = QDoubleSpinBox()
                control.setDecimals(3)
                control.setRange(0.0, 1.0)
                control.setSingleStep(0.01)
                control.setValue(float(value))
                row.append(control)
            rows.append(row)
        return rows

    def _make_perspective_defaults_group(self) -> QGroupBox:
        group = QGroupBox("透视默认四点（归一化坐标 0–1）")
        grid = QGridLayout(group)
        grid.addWidget(QLabel("点序"), 0, 0)
        for column, title in enumerate(("源 X", "源 Y", "目标 X", "目标 Y"), start=1):
            grid.addWidget(QLabel(title), 0, column)
        for index in range(4):
            grid.addWidget(QLabel(str(index + 1)), index + 1, 0)
            controls = (
                self.perspective_source_points[index]
                + self.perspective_target_points[index]
            )
            for column, control in enumerate(controls, start=1):
                grid.addWidget(control, index + 1, column)
        grid.addWidget(
            QLabel("点序：左上、右上、右下、左下。多点模式可继续添加点对。"),
            5,
            0,
            1,
            5,
        )
        return group

    def _add_class(self) -> None:
        name, accepted = QInputDialog.getText(self, "新增类别", "类别名称：")
        if accepted and name.strip():
            if self.class_list.findItems(name.strip(), Qt.MatchFlag.MatchExactly):
                QMessageBox.warning(self, "类别重复", "该类别名称已存在。")
                return
            self.class_list.addItem(name.strip())

    def _edit_class(self) -> None:
        item = self.class_list.currentItem()
        if item is None:
            return
        name, accepted = QInputDialog.getText(
            self, "重命名类别", "类别名称：", text=item.text()
        )
        if accepted and name.strip():
            matches = self.class_list.findItems(name.strip(), Qt.MatchFlag.MatchExactly)
            if matches and matches[0] is not item:
                QMessageBox.warning(self, "类别重复", "该类别名称已存在。")
                return
            item.setText(name.strip())

    def _remove_class(self) -> None:
        item = self.class_list.currentItem()
        if item is None:
            return
        if self.class_list.count() == 1:
            QMessageBox.warning(self, "无法删除", "至少保留一个类别。")
            return
        self.class_list.takeItem(self.class_list.row(item))
