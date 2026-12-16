from pathlib import Path

from PySide6.QtCore import QThread, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout,
)
from dataset_config import dataset_root, prepare_export, publish_export


class DatasetScan(QThread):
    def __init__(self, options, parent):
        super().__init__(parent)
        self.options = options
        self.plan = None
        self.error = ""

    def run(self):
        try:
            self.plan = prepare_export(**self.options, stop=self.isInterruptionRequested)
        except Exception as error:
            self.error = str(error)


class DatasetConfigDialog(QDialog):
    def __init__(self, root: Path, task: str, names: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("生成数据集配置")
        self.resize(690, 620)
        self.result_path = None
        self.worker = None
        self.plan = None
        self.originals = {}
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.root = QLineEdit(str(root))
        browse = QPushButton("选择目录…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.root, 1)
        row.addWidget(browse)
        form.addRow("数据集目录", row)
        self.task = QComboBox()
        self.task.addItem("自动识别", "auto")
        for value, title in (("detect","检测"),("pose","姿态"),("segment","分割"),("obb","旋转框")):
            self.task.addItem(f"{title} · {value}", value)
        self.task.setToolTip(f"当前任务为 {task}。自动检查全部标签，有歧义时请手动选择。")
        self.dims = QComboBox()
        for title, value in (("点格式 · 自动", 0), ("XY · 两列", 2), ("XYV · 三列", 3)):
            self.dims.addItem(title, value)
        self.dims.hide()
        self.task.currentIndexChanged.connect(lambda: self.dims.setVisible(self.task.currentData()=="pose"))
        self.ratio = QSpinBox()
        self.ratio.setRange(1, 99)
        self.ratio.setValue(20)
        self.ratio.setSuffix(" %")
        row = QHBoxLayout()
        row.addWidget(self.task)
        row.addWidget(self.dims)
        row.addStretch()
        row.addWidget(QLabel("未划分时，验证集占"))
        row.addWidget(self.ratio)
        form.addRow("训练任务", row)
        self.names = QPlainTextEdit()
        self.names.setPlainText("\n".join(names))
        self.names.setMaximumHeight(97)
        self.names.setPlaceholderText("每行一个类别，第一行对应 ID 0")
        load = QPushButton("读取类别文件…")
        load.clicked.connect(self._load_names)
        row = QHBoxLayout()
        row.addWidget(self.names, 1)
        row.addWidget(load)
        form.addRow("类别（从 0 起）", row)
        self.format = QComboBox()
        self.format.addItems(["data.yaml", "data.yml", "不生成 YAML"])
        self.classes = QCheckBox("classes.txt")
        self.lists = QCheckBox("图片清单 TXT")
        row = QHBoxLayout()
        row.addWidget(self.format)
        row.addWidget(self.classes)
        row.addWidget(self.lists)
        form.addRow("输出文件", row)
        self.include_missing = QCheckBox("将缺少标签的图片也作为背景样本")
        form.addRow("", self.include_missing)
        hint = QLabel("支持 image / lab 和 images / labels，train、val 可放在外层或内层。文件写入数据集根目录。优先沿用已有划分，按比例划分或过滤图片时自动生成所需清单。"
                      "默认跳过没有标签的训练和验证图片，保留空标签与测试图片。只读取磁盘上已保存的标注。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setPlaceholderText("点击「检查并预览」查看划分结果、类别与将要写入的文件。")
        layout.addWidget(self.preview, 1)
        row = QHBoxLayout()
        self.check = QPushButton("检查并预览")
        self.check.setDefault(True)
        self.check.clicked.connect(self._scan)
        row.addWidget(self.check)
        row.addStretch()
        self.write = QPushButton("生成配置")
        self.write.clicked.connect(self._write)
        row.addWidget(self.write)
        close = QPushButton("取消")
        close.clicked.connect(self.reject)
        row.addWidget(close)
        layout.addLayout(row)
        for signal in (self.root.textChanged, self.task.currentIndexChanged, self.dims.currentIndexChanged, self.ratio.valueChanged,
                       self.names.textChanged, self.format.currentIndexChanged, self.classes.toggled,
                       self.lists.toggled, self.include_missing.toggled):
            signal.connect(self._invalidate)
        self._invalidate()

    def _invalidate(self, *_):
        self.plan = None
        self.write.setEnabled(False)
        self.summary.setText("先检查目录和标签，再确认输出。")
        self.preview.clear()

    def _browse(self):
        selected = QFileDialog.getExistingDirectory(self, "选择 YOLO 数据集根目录", self.root.text())
        if selected:
            self.root.setText(str(dataset_root(Path(selected))))

    def _load_names(self):
        path, _ = QFileDialog.getOpenFileName(self, "读取类别名称", self.root.text(), "类别文件 (*.txt *.names)")
        if path:
            try:
                self.names.setPlainText(Path(path).read_text(encoding="utf-8-sig").rstrip("\r\n"))
            except (OSError, UnicodeError) as error:
                QMessageBox.warning(self, "无法读取类别", str(error))

    def _options(self):
        if not self.root.text().strip():
            raise ValueError("请先选择数据集目录。")
        return dict(root=Path(self.root.text().strip()),
                    names=[line.strip() for line in self.names.toPlainText().splitlines()],
                    task=self.task.currentData(),
                    dimensions=self.dims.currentData() if self.task.currentData()=="pose" else 0, val_percent=self.ratio.value(),
                    yaml_name=self.format.currentText() if self.format.currentIndex() != 2 else "",
                    classes_txt=self.classes.isChecked(), lists=self.lists.isChecked(),
                    include_missing=self.include_missing.isChecked())

    def _scan(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            return
        self._invalidate()
        try:
            options = self._options()
        except ValueError as error:
            self.summary.setText(str(error))
            return
        self.check.setText("停止检查")
        self.summary.setText("正在检查图片、类别编号和标签格式…")
        self.worker = DatasetScan(options, self)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _finished(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        self.check.setText("检查并预览")
        if worker.error:
            self.summary.setText("检查未通过")
            self.preview.setPlainText(worker.error)
            return
        try:
            if self._options() != worker.options:
                self.summary.setText("选项已变更，请重新检查。")
                return
            plan = worker.plan
            self.originals = {name: (plan.root / name).read_bytes() if (plan.root / name).exists() else None
                              for name in plan.files}
        except (ValueError, OSError) as error:
            self.summary.setText(str(error))
            return
        self.plan = plan
        self.summary.setText(plan.summary)
        blocks = [f"输出目录  {plan.root}"]
        for name, content in plan.files.items():
            title = name + ("（已存在）" if self.originals[name] is not None else "")
            lines = content.splitlines()
            blocks.append(title + "\n" + "\n".join(lines[:10]) + ("\n…" if len(lines) > 10 else ""))
        self.preview.setPlainText("\n\n".join(blocks))
        self.write.setEnabled(True)

    def _write(self):
        if self.plan is None:
            return
        exists = [name for name, data in self.originals.items() if data is not None]
        if exists and QMessageBox.question(
            self, "确认覆盖", "以下文件已存在，是否覆盖？\n" + "\n".join(exists),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            publish_export(self.plan, self.originals)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "生成失败", str(error))
            return
        if self.plan.yaml_name:
            self.result_path = self.plan.root / self.plan.yaml_name
        self.accept()

    def reject(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.summary.setText("正在停止检查，请稍后关闭。")
            return
        super().reject()
