from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import (
    QDialog, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
    QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)


GUIDE_VERSION = 12
GUIDE_NAME = "小蓝"

SCENES = {
    "welcome": (
        "标注工作台",
        f"嗨，我是{GUIDE_NAME}。选一项想了解的操作，随时可以回到这里换个主题。",
        (
            ("整理已有数据集", "dataset"),
            ("截图、摄像机和视频", "capture"),
            ("画框、姿态和实例分割", "edit"),
            ("透视校正与双向标点", "perspective"),
            ("保存、撤销与复查", "save"),
            ("模型预标注、训练和导出", "model"),
            ("生成数据集配置", "config"),
            ("快捷键与工作台", "workspace"),
        ),
    ),
    "dataset": (
        "打开已有数据集",
        "将图片或文件夹拖入工作台，也可点「导入数据集」。支持 train/image 配 train/lab、image/train 配 lab/train 和 images 配 labels。只想标注训练集时，拖入 train 即可。"
        "标签另放时，打开顶部「标签」菜单，选择「导入标签目录」，也可以用「导入当前标签」指定当前图的标签文件。",
        (("图片怎么翻页？", "navigation"), ("回到目录", "welcome")),
    ),
    "navigation": (
        "浏览和放大图片",
        "导入多张图片后，用 A / D 或底部预览旁的按钮翻页。上一张和下一张的缩略图可以帮你确认位置。"
        "在画布上用 Ctrl+滚轮缩放、滚轮上下平移、Shift+滚轮左右平移，双击鼠标中键可恢复初始视图。",
        (("继续看保存和复查", "save"), ("回到目录", "welcome")),
    ),
    "capture": (
        "准备新素材",
        "用「截图」圈出屏幕的一部分，也可以用设置中的全局截图快捷键。"
        "用「导入图片」打开本地图片。用「导入视频」时默认每隔 15 帧提取一张，间隔可自行设置。",
        (("看看摄像机怎么用", "camera"), ("回到目录", "welcome")),
    ),
    "camera": (
        "摄像机与 OBS 虚拟摄像机",
        "选择摄像机后可截帧标注或录制 MP4。启用「实时推理」后，截帧会带上当前预览的检测结果。"
        "使用 OBS 时先试「自动」比例，画面变形时可在「画面比例」里选与 OBS 输出一致的比例。",
        (("看看怎么画框", "edit"), ("回到目录", "welcome")),
    ),
    "edit": (
        "给目标画框",
        "左键定起点，再点左键或右键确认。移到画布黑边时，十字线会贴住图片边缘，在黑边也能起框或收框。拖动框内可移动，拖动角点可改大小。"
        "右侧角度滑块可以粗调，旁边的数值框可以每次微调 0.1°。",
        (("姿态关键点", "pose"), ("实例分割", "segment"), ("保存和复查", "save"), ("回到目录", "welcome")),
    ),
    "pose": (
        "标注姿态",
        "切到 pose 后，先画框并选中目标，再用「连续加点」依次点击关键点。「完成加点 / 移动点」可拖动改点，「首尾连线」控制是否闭合。"
        "选择 XY 或 XYV 和点数。删除选中点保留编号，「移除末点」才减少点数。",
        (("关键点格式与转换", "training_points"), ("双向标点", "paired_pose"), ("实例分割", "segment"), ("回到目录", "welcome")),
    ),
    "perspective": (
        "透视校正 · 先选校正范围",
        "打开「透视校正」。同一平面选「整图校正」，只取一个框选「单目标校正」，各自拉正选「多目标独立校正」。"
        "按 A / D 切换目标，Ctrl+1 / 2 / 3 切换范围，H 显示或隐藏全部目标框。应用或导出后会记住范围和输出尺寸。",
        (("多点与网格", "pairs"), ("控制点转关键点", "training_points"), ("双向标点", "paired_pose"), ("导出校正样本", "rectified"), ("模板与图片", "template"), ("回到目录", "welcome")),
    ),
    "pairs": (
        "多点与网格 · 配对校准",
        "切换到「多点透视」或「三角网格」，选「成对加点」，先点左图，再点右图对应位置。右键结束。"
        "多点透视会标红排除点，误差按输出像素计算。网格适合局部校正，出现翻折请移动点或撤销，网格外无法反算。",
        (("双向标点", "paired_pose"), ("复用和导出", "template"), ("回到目录", "welcome")),
    ),
    "training_points": (
        "把校正控制点用作训练点",
        "在 pose 模式选中目标。若场地四角就是训练点，请将点数设为 4，再打开透视校正。调整四角后点「控制点转关键点」，按 S 编号复制有效点。"
        "两组点随后独立移动。XY 每点两列，四点共 13 列。XYV 多一列可见度，四点共 17 列。",
        (("双向标点", "paired_pose"), ("导出校正样本", "rectified"), ("回到透视校正", "perspective"), ("回到目录", "welcome")),
    ),
    "rectified": (
        "逐框检查，再批量导出",
        "绿色框会写入当前标签，橙色虚线框仅供参考。多目标模式下点「批量导出图和标签」，每个目标单独生成 PNG 和 TXT。"
        "核对跳过的编号、未调整框和越界点，有问题选「否」返回调整。原图标签需「应用并返回」后按 Ctrl+S。",
        (("生成数据集配置", "config"), ("回到透视校正", "perspective"), ("回到目录", "welcome")),
    ),
    "paired_pose": (
        "双向标点 · 保存到原图",
        "先在 pose 中选中目标，打开「透视校正」并选「标注关键点」。两边的十字线同步定位，点击添加，拖动调整。"
        "控制点默认只校准画面。主界面保存的是原图坐标，校准参数保存在同名 .pose.json 中。",
        (("透视校正", "perspective"), ("控制点转关键点", "training_points"), ("导出校正样本", "rectified"), ("回到目录", "welcome")),
    ),
    "template": (
        "模板与图片",
        "固定机位可以「保存模板」，下次打开图片后用「读取模板」恢复点对、模式和输出尺寸。换机位后先核对位置。"
        "「仅导出 PNG」另存干净的校正图，不带网格或标记。整图校正跨会话复用需保存模板。",
        (("回到透视校正", "perspective"), ("回到目录", "welcome")),
    ),
    "segment": (
        "用魔棒、画笔和橡皮做分割",
        "切到 segment 后，用魔棒按颜色取区域，再用画笔补选、橡皮擦除。"
        "画笔与橡皮共用半径设置，默认用 M、B、E 切换这三种工具。",
        (("继续看保存和复查", "save"), ("回到目录", "welcome")),
    ),
    "save": (
        "保存、撤销与复查",
        "Ctrl+S 保存，底部显示标签路径和保存状态。导入的数据集会写回源标签。"
        "新素材按 sample_000001 编号保存，导入的标签保留原名。选中列表中的框，默认 Delete 删除、Ctrl+Z 撤销、Ctrl+Y 重做；快捷键可在设置中修改。"
        "翻页时会保留草稿，关闭或切换数据集时可选择保存、放弃或取消。",
        (("继续看模型功能", "model"), ("回到目录", "welcome")),
    ),
    "model": (
        "模型预标注",
        "在顶部「模型」菜单中用「导入模型」选择与当前任务匹配的模型。点「模型预标注」，或用默认快捷键 Ctrl+P，"
        "把预测结果放到当前图片上，再人工调整和保存。",
        (("训练与导出", "training"), ("回到目录", "welcome")),
    ),
    "config": (
        "生成数据集配置",
        "先在工作台点「保存全部」，再打开「生成配置」。选数据集根目录和任务，确认每行一个类别，顺序与标签编号一致。"
        "点「检查并预览」。若列数有歧义，手动选择任务，姿态可指定 XY / XYV。核对点数、列数和类别后生成 YAML。",
        (("继续看训练", "training"), ("回到目录", "welcome")),
    ),
    "training": (
        "训练与导出模型",
        "先点「保存全部」，再用「生成配置」检查数据集，生成 data.yaml 或类别清单。已有划分会保留，未划分时可设置验证集比例。生成的 YAML 会自动填入「训练」窗口，默认模型为 YOLO26。"
        "如果要把 PT 模型转换为 ONNX，打开「模型」菜单，选「导出 ONNX」并选择保存位置。",
        (("回到目录", "welcome"), ("进入工作台", None)),
    ),
    "workspace": (
        "设置快捷键与窗口大小",
        "在「设置 → 快捷键」按模块改键。工作台用 A / D 翻图，透视校正用 A / D 切换目标。到「设置 → 透视校正」可关闭或清除输出尺寸和范围记忆。"
        "想扩大工作区，可拖动窗口边缘，或点击标题栏的最大化。"
        "关闭工作台后，可以点击系统托盘图标重新打开。",
        (("回到目录", "welcome"), ("进入工作台", None)),
    ),
}

CAPTIONS = {
    "welcome": "第一次标注？依次试试导入数据集、框选目标、保存。",
    "dataset": "先选第二行的任务，再导入数据集。单独的标签从第一行导入。",
    "navigation": "数字表示当前页和总页数，两边是相邻图片的缩略图。",
    "capture": "从第一行选择本地视频、屏幕截图或摄像机。",
    "camera": "示例中的 OBS 输出为 16:9，在第二行选好比例后再截帧。",
    "edit": "拖动方形角点调整大小，右上角的滑块控制旋转角度。",
    "pose": "示例已加 3 个点。要改位置，先点「完成加点 / 移动点」。",
    "perspective": "将左图 S1 到 S4 对齐场地四角，右图按 2:1 拉正。",
    "pairs": "同一位置先在左图点 S5，再在右图点 T5，完成第 5 对。",
    "training_points": "S1 到 S4 转为 P1 到 P4。已有训练点时会提示替换，可撤销。",
    "rectified": "上方切换目标，右下方批量导出。生成配置时选择新建的 rectified_ 任务目录。",
    "paired_pose": "拖动右图 P2，左图同步更新。应用并返回后按 Ctrl+S。",
    "template": "先保存模板。打开同一机位的新图后，再读取模板。",
    "segment": "浅色填充是选区。用画笔补选，用橡皮去掉多选区域。",
    "save": "「保存」只写入当前图片的标注，「保存全部」处理所有修改。",
    "model": "先在第一行导入模型，再点第二行的「模型预标注」。",
    "config": "示例选择了 data.yaml 和 classes.txt，第一行 court 对应类别 0。",
    "training": "先保存全部，再生成配置，最后进入训练。",
    "workspace": "设置和使用引导都在工作台右上角。",
}


class GuideImage(QPushButton):
    def __init__(self):
        super().__init__()
        self.pixmap = QPixmap()
        self.setObjectName("figure")
        self.setAutoDefault(False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("点击查看大图")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.pixmap.isNull():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        bounds = self.rect().adjusted(5, 5, -5, -5)
        target = self.pixmap.rect()
        target.setSize(target.size().scaled(bounds.size().boundedTo(target.size()),
                                            Qt.AspectRatioMode.KeepAspectRatio))
        target.moveCenter(bounds.center())
        painter.drawPixmap(target, self.pixmap)
        painter.end()


class GuideDialog(QDialog):
    def __init__(self, artwork: Path, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{GUIDE_NAME} · 标注工作台入门")
        area = self.screen().availableGeometry().size()
        self.resize(QSize(824, 646).boundedTo(area - QSize(40, 78)))
        self.setStyleSheet("""
            GuideDialog { background: #111e39; }
            QLabel { color: #e8f2ff; }
            QLabel#sceneTitle { color: #8bc6ff; font-size: 22px; font-weight: bold; }
            QLabel#speaker { color: #a9d5ff; font-weight: bold; }
            QLabel#dialogue { font-size: 15px; background: #192d50; padding: 12px; border-radius: 6px; }
            QScrollArea, QWidget#guideContent { background: #111e39; border: none; }
            QPushButton { color: #e9f3ff; background: #254776; border: 1px solid #476b9d; padding: 8px 12px; }
            QPushButton:hover, QPushButton:focus { background: #3464a0; }
            QPushButton#figure { background: #0c172b; border: 1px solid #30496b; border-radius: 7px; padding: 0; }
            QPushButton#figure:hover, QPushButton#figure:focus { border-color: #8bc6ff; }
        """)
        self.artwork = QPixmap(str(artwork))
        self.image_dir = artwork.parent / "guide"
        self.license_path = artwork.parent.parent / "LICENSE"
        header = QHBoxLayout()
        self.portrait = QLabel()
        self.portrait.setFixedSize(64, 64)
        self.portrait.setVisible(not self.artwork.isNull())
        self.portrait.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.addWidget(self.portrait)
        identity = QVBoxLayout()
        self.title = QLabel()
        self.title.setObjectName("sceneTitle")
        identity.addWidget(self.title)
        speaker = QLabel(f"{GUIDE_NAME} · LabelingCapture 使用引导")
        speaker.setObjectName("speaker")
        identity.addWidget(speaker)
        header.addLayout(identity, 1)

        self.dialogue = QLabel()
        self.dialogue.setObjectName("dialogue")
        self.dialogue.setWordWrap(True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        outer.addWidget(self.scroll)
        body = QWidget()
        body.setObjectName("guideContent")
        self.scroll.setWidget(body)
        self.content_layout = layout = QVBoxLayout(body)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)
        layout.addLayout(header)
        layout.addWidget(self.dialogue)
        self.figure = GuideImage()
        self.figure.clicked.connect(self.show_large_image)
        layout.addWidget(self.figure, 1)
        self.caption = QLabel()
        self.caption.setWordWrap(True)
        self.caption.linkActivated.connect(self.show_large_image)
        layout.addWidget(self.caption)
        choices = QGridLayout()
        self.buttons = [QPushButton() for _ in range(max(len(options) for _, _, options in SCENES.values()))]
        for index, button in enumerate(self.buttons):
            button.clicked.connect(lambda _checked=False, index=index: self.choose(index))
            choices.addWidget(button, index // 2, index % 2)
        layout.addLayout(choices)
        layout.addStretch()
        footer = QHBoxLayout()
        repository = QLabel(
            '<a href="https://github.com/lukkad612/LabelingCapture/tags" '
            'style="color:#8bc6ff">仓库 · 版本与更新</a>'
        )
        repository.setOpenExternalLinks(True)
        repository.setToolTip("https://github.com/lukkad612/LabelingCapture/tags")
        footer.addWidget(repository)
        if self.license_path.is_file():
            license_link = QLabel('<a href="license" style="color:#8bc6ff">AGPL-3.0 · 许可与源码</a>')
            license_link.linkActivated.connect(self.show_license)
            footer.addSpacing(12)
            footer.addWidget(license_link)
        footer.addStretch()
        skip = QPushButton("跳过引导")
        skip.clicked.connect(self.accept)
        footer.addWidget(skip)
        layout.addLayout(footer)
        self.show_scene("welcome")

    def show_license(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("LabelingCapture · AGPL-3.0-only")
        dialog.setStyleSheet("QDialog { background: #111e39; } QLabel { color: #e8f2ff; }")
        layout = QVBoxLayout(dialog)
        note = QLabel("本版采用 GNU AGPL 第 3 版，不提供担保。安装目录的 Source 文件夹含本版源码和构建脚本。"
                      "第三方组件与素材说明见 THIRD_PARTY_NOTICES.md。")
        note.setWordWrap(True)
        layout.addWidget(note)
        text = QPlainTextEdit()
        text.setReadOnly(True)
        try:
            text.setPlainText(self.license_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError):
            text.setPlainText("无法读取许可文件，请查看安装目录中的 LICENSE。")
        layout.addWidget(text)
        dialog.resize(self.size())
        dialog.exec()
        dialog.deleteLater()

    def show_large_image(self):
        if self.figure.pixmap.isNull():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self.title.text() + " · 操作示例（Esc 返回）")
        layout = QVBoxLayout(dialog)
        scroll = QScrollArea()
        scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        full = QLabel()
        pixmap = self.figure.pixmap
        if pixmap.width() < 740:
            pixmap = pixmap.scaledToWidth(min(920, pixmap.width()*2), Qt.TransformationMode.SmoothTransformation)
        full.setPixmap(pixmap)
        full.setFixedSize(pixmap.size())
        scroll.setWidget(full)
        layout.addWidget(scroll)
        area = self.screen().availableGeometry().size()
        dialog.resize((full.size() + QSize(50, 50)).boundedTo(area - QSize(40, 78)))
        dialog.exec()
        dialog.deleteLater()

    def show_scene(self, scene: str) -> None:
        title, dialogue, self.options = SCENES[scene]
        self.title.setText(title)
        self.dialogue.setText(dialogue)
        self.figure.pixmap = QPixmap(str(self.image_dir / f"{scene}.png"))
        visible = not self.figure.pixmap.isNull()
        self.figure.setVisible(visible)
        self.caption.setVisible(visible)
        self.content_layout.setStretch(5, int(not visible or self.figure.pixmap.height() < 160))
        if visible:
            description = CAPTIONS[scene]
            self.figure.setAccessibleName("放大示例图。" + description)
            self.figure.setMinimumHeight(min(160, self.figure.pixmap.height()+14))
            self.figure.setMaximumHeight(max(110, self.figure.pixmap.height()+22))
            self.figure.update()
            self.caption.setText(description + '　<a href="zoom" style="color:#8bc6ff">点击放大</a>')
        if not self.artwork.isNull():
            column, row = {"capture": (1, 0), "edit": (0, 1), "save": (0, 2), "model": (1, 2)}.get(scene, (0, 0))
            portrait = self.artwork.copy(1035 + column * 245, 25 + row * 244, 225, 222)
            self.portrait.setPixmap(portrait.scaled(
                self.portrait.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
        for index, button in enumerate(self.buttons):
            button.setVisible(index < len(self.options))
            if index < len(self.options):
                button.setText(self.options[index][0])
        self.buttons[0].setFocus()
        self.scroll.verticalScrollBar().setValue(0)

    def choose(self, index: int) -> None:
        destination = self.options[index][1]
        if destination is None:
            self.accept()
        else:
            self.show_scene(destination)

