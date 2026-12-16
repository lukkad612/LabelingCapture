import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2
import numpy as np
from PySide6.QtCore import Qt, QEvent
from PySide6.QtWidgets import QApplication, QToolButton

from main import AppController, DEFAULT_SETTINGS


class WorkspaceToolbarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        with patch("main.keyboard.Listener"):
            self.c = AppController(self.app, self.root, deepcopy(DEFAULT_SETTINGS))
        self.c.show_main()
        self.e = self.c.editor
        self.resize(1172)

    def tearDown(self):
        self.c.quit()
        self.e.hide()
        self.e.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def resize(self, width):
        self.e.resize(width, 710)
        for _ in range(3):
            self.app.processEvents()

    def test_buttons_fit_and_recover_after_resize(self):
        for width in (1172, 810, 700, 1040, 1400):
            self.resize(width)
            for strip in (self.e.file_strip, self.e.edit_strip):
                controls = [button for _, button in strip.buttons if button.isVisible()]
                for button in controls:
                    self.assertTrue(button.toolTip())
                    self.assertTrue(button.accessibleName())
                    self.assertFalse(button.icon().isNull())
                    self.assertTrue(strip.rect().contains(button.geometry()), button.text())
                    self.assertGreaterEqual(button.width(), button.minimumSizeHint().width())
                for left, right in zip(controls, controls[1:]):
                    self.assertLess(left.geometry().right(), right.x())
        self.assertEqual(self.e.action_shortcut_buttons["save"].toolButtonStyle(),
                         Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.assertLess(self.e.empty_image.y() + self.e.empty_image.parentWidget().y(), 125)
        self.assertGreater(self.e.empty_image.width(), self.e.sidebar.width())

    def test_menus_dispatch_and_export_action_state(self):
        actions = {a.text(): a for b in self.e.file_strip.findChildren(QToolButton)
                   if b.menu() for a in b.menu().actions()}
        self.assertEqual(set(actions), {"导入当前标签", "导入标签目录", "导入模型", "导出 ONNX"})
        with patch("main.QFileDialog.getOpenFileName", return_value=("", "")) as browse:
            actions["导入模型"].trigger()
            browse.assert_called_once()
        self.e.export_button.setEnabled(False)
        self.assertFalse(actions["导出 ONNX"].isEnabled())
        self.assertTrue(actions["导入模型"].isEnabled())

    def test_task_tools_and_keyboard_hints(self):
        for task in ("pose", "segment", "detect"):
            self.e.task_combo.setCurrentIndex(self.e.task_combo.findData(task))
            self.app.processEvents()
            self.assertEqual(self.e.point_tool_button.isVisible(), task == "pose")
            self.assertEqual(self.e.pose_tools.isVisible(), task == "pose")
            self.assertEqual(self.e.segment_tools.isVisible(), task == "segment")
            self.assertEqual(self.e.angle_tools.isVisible(), task == "detect")
        self.e.configure_shortcuts({"save": "F7"})
        save = self.e.action_shortcut_buttons["save"]
        self.assertEqual(save.text(), "保存")
        self.assertIn("F7", save.toolTip())

    def test_navigation_only_for_multiple_files(self):
        self.assertFalse(self.e.navigation.isVisible())
        self.assertFalse(self.e.save_all_button.isEnabled())
        paths = []
        for i in range(3):
            file = self.root / f"{i}.png"
            file.write_bytes(cv2.imencode(".png", np.zeros((60, 100, 3), np.uint8))[1].tobytes())
            paths.append(str(file))
        self.c._set_image_files(paths[:1])
        self.assertFalse(self.e.navigation.isVisible())
        self.c._set_image_files(paths)
        self.app.processEvents()
        self.assertTrue(self.e.navigation.isVisible())
        self.assertTrue(self.e.save_all_button.isEnabled())
        self.assertEqual(self.e.page_counter.text(), "1 / 3")
        prev, nxt = self.e.neighbors
        self.assertFalse(prev[1].isEnabled())
        nxt[1].click()
        self.assertEqual(self.e.page_counter.text(), "2 / 3")
        self.assertFalse(prev[2].pixmap().isNull())
        prev[1].click()
        self.assertEqual(self.c.image_index, 0)
