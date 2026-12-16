"""Run python tests/render_guide.py from the source root to refresh guide images."""
import os
from pathlib import Path
import sys
from copy import deepcopy
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_SCALE_FACTOR"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from PySide6.QtCore import Qt, QPoint, QRect, QEvent
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget, QAbstractButton, QMessageBox

from annotation import Annotation
from capture_dialog import CameraDialog
from dataset_dialog import DatasetConfigDialog
from main import AppController, DEFAULT_SETTINGS, _application_stylesheet
from perspective_dialog import PerspectiveDialog
from perspective import default_plan


class Highlights(QWidget):
    def __init__(self, parent, targets):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.resize(parent.size())
        self.boxes = []
        for item in targets:
            if isinstance(item, str):
                item = next(b for b in parent.findChildren(QAbstractButton)
                            if b.isVisible() and b.text() == item)
            assert item.isVisible()
            self.boxes.append(QRect(item.mapTo(parent, QPoint()), item.size()))
        self.show()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#ee5a23"), 2.5))
        for box in self.boxes:
            painter.drawRoundedRect(box.adjusted(-1, -1, 1, 1), 5, 5)
        painter.end()


def settle():
    for _ in range(4):
        QApplication.processEvents()


def capture(window, name, *targets, rect=None):
    settle()
    overlay = Highlights(window, targets)
    if rect is None:
        rect = QRect()
        for r in overlay.boxes:
            rect = rect.united(r)
        rect = rect.adjusted(-42, -20, 42, 20).intersected(window.rect())
    path = ROOT / "picture" / "guide" / (name + ".png")
    path.parent.mkdir(exist_ok=True)
    assert window.grab(rect).save(str(path))
    print(name, rect.getRect())
    overlay.hide()
    overlay.deleteLater()


def court():
    image = np.full((640, 920, 3), (27, 107, 120), np.uint8)
    floor = np.full((360, 720, 3), (212, 129, 74), np.uint8)
    for x in range(0, 720, 28):
        cv2.line(floor, (x, 0), (x, 359), (219, 140, 76), 2)
    cv2.rectangle(floor, (1, 1), (719, 359), (252, 249, 241), 6)
    for x in [240, 360, 480]:
        cv2.line(floor, (x, 0), (x, 360), (252, 249, 241), 4)
    corners = np.float32([[156, 160], [691, 95], [848, 456], [90, 557]])
    matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [719, 0], [719, 359], [0, 359]]), corners)
    cv2.warpPerspective(floor, matrix, (920, 640), dst=image, borderMode=cv2.BORDER_TRANSPARENT)
    return image, corners


def run(app, root):
    image, corners = court()
    c = AppController(app, root, deepcopy(DEFAULT_SETTINGS))
    c.show_main()
    e = c.editor
    e.resize(1172, 630)
    files = []
    for i in range(3):
        path = root / f"court-{i}.png"
        path.write_bytes(cv2.imencode(".png", image[:, :, ::-1])[1].tobytes())
        files.append(str(path))
    c._set_image_files(files, {})
    c.navigate_image(1)
    settle()

    def show_annotation(a):
        e.annotations.append(a)
        e.canvas.selected_box = 0
        e.canvas.selection_changed.emit(0)
        e.canvas.changed.emit()
        settle()

    show_annotation(Annotation([86, 92, 850, 560]))
    capture(e, "welcome", "导入数据集", e.box_tool_button, "保存", rect=QRect(0, 0, e.width(), 308))
    capture(e, "dataset", e.task_combo, "导入数据集", "标签", rect=QRect(0, 0, 471, 91))
    capture(e, "workspace", "设置", rect=QRect(e.width()-339, 0, 339, 46))
    capture(e, "capture", "导入视频", "截图", "摄像机", rect=QRect(0, 0, 564, 46))
    capture(e, "navigation", e.navigation, rect=QRect(0, e.height()-42, 304, 42))
    capture(e, "save", "保存", "保存全部", rect=QRect(754, 45, 418, 46))
    capture(e, "model", "模型", "模型预标注", rect=QRect(0, 0, 747, 91))
    capture(e, "training", "生成配置", "训练", "保存全部", rect=QRect(565, 0, 607, 91))
    capture(e, "edit", e.box_tool_button, e.angle_tools, rect=QRect(0, 45, e.width(), e.height()-88))
    e.annotations.clear()
    e.task_combo.setCurrentIndex(1)
    a = Annotation([90, 95, 848, 557], keypoints=[(235, 294), (466, 220), (650, 340)])
    show_annotation(a)
    e.point_tool_button.click()
    capture(e, "pose", e.task_combo, e.point_tool_button, e.pose_tools,
            rect=QRect(0, 45, e.width(), e.height()-88))
    p = default_plan(image.shape, source=corners)
    p["size"] = [1200, 600]
    d = PerspectiveDialog(image, p, a, e, target_name="Pose 目标 1")
    d.show()
    d.resize(980, 660)
    settle()
    d.ratio.setCurrentIndex(d.ratio.findData(2.0))
    capture(d, "perspective", d.scope, d.mode, d.ratio, rect=QRect(0, 0, d.width(), d.table.y()-2))
    capture(d, "training_points", d.convert_button, rect=QRect(0, 0, d.width(), d.table.y()-2))
    d.mode.setCurrentIndex(2)
    d.tools["pair"].click()
    d.pair_click(0, (400, 333))
    d.pair_click(1, d.model.map((400, 333)))
    capture(d, "pairs", d.mode, d.tools["pair"], rect=QRect(0, 0, d.width(), d.table.y()-2))
    d.tools["pose"].click()
    d.resize(920, 496)
    settle()
    d.aim(1, (900, 186))
    capture(d, "paired_pose", d.tools["pose"], d.apply_button, rect=d.rect())
    capture(d, "template", "读取模板", "保存模板",
            rect=QRect(d.width()-310, d.reset_button.y()-4, 310, d.reset_button.height()+10))
    d.close()
    b = Annotation([260, 160, 445, 366], keypoints=[(353, 255)])
    a.calibration = p
    d = PerspectiveDialog(image, p, a, e, annotations=[a,b], pose_index=0)
    d.scope.setCurrentIndex(2)
    d.show()
    d.tools["pose"].click()
    d.resize(980, 520)
    settle()
    capture(d, "rectified", d.scope, d.target, d.show_boxes, d.sample_button, rect=d.rect())
    d.close()
    e.annotations.clear()
    e.task_combo.setCurrentIndex(2)
    show_annotation(Annotation([90, 95, 848, 557], polygon=list(map(tuple, corners.tolist()))))
    capture(e, "segment", e.task_combo, e.segment_tools, rect=QRect(0, 45, e.width(), e.height()-88))
    config = DatasetConfigDialog(Path("D:/datasets/court"), "detect", ["court"])
    config.classes.setChecked(True)
    config.show()
    settle()
    capture(config, "config", config.task, config.format, config.classes,
            rect=QRect(0, 0, config.width(), config.include_missing.y()+27))
    config.close()
    with patch.object(CameraDialog, "_open_camera"):
        camera = CameraDialog()
        camera._timer.stop()
        camera.resize(845, 493)
        camera.show()
        camera.aspect_combo.setCurrentIndex(1)
        capture(camera, "camera", camera.aspect_combo, "截取当前帧并标注",
                rect=QRect(0, 0, camera.width(), 86))
        camera.close()
    c.quit()


if __name__ == "__main__":
    app = QApplication([])
    QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
    app.setFont(QFont("Microsoft YaHei", 9))
    app.setStyle("Fusion")
    app.setStyleSheet(_application_stylesheet())
    with TemporaryDirectory() as tmp, patch("main.keyboard.Listener"), patch(
        "main.QMessageBox.question", return_value=QMessageBox.StandardButton.Discard
    ):
        run(app, Path(tmp))
        for widget in QApplication.topLevelWidgets():
            widget.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
