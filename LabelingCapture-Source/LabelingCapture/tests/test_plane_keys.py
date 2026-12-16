import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog
from annotation import Annotation, AnnotationDialog
from main import AppController, DEFAULT_SETTINGS, _load_settings, _validate_settings
from perspective import default_plan
from perspective_dialog import PerspectiveDialog
from settings_dialog import SettingsDialog


class PlaneKeysTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.image = np.zeros((160, 320, 3), np.uint8)
        self.items = [Annotation([x, 20, x+65, 135]) for x in (10, 104, 205)]

    def workspace(self, **kw):
        d = PerspectiveDialog(self.image, default_plan(self.image.shape), annotations=self.items, **kw)
        d.show()
        d.activateWindow()
        self.app.processEvents()
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.close)
        return d

    def press(self, key, ctrl=False):
        QTest.keyClick(self.app.focusWidget(), key, Qt.ControlModifier if ctrl else Qt.NoModifier)
        self.app.processEvents()

    def test_switch_from_canvas_and_number_editor(self):
        self.items[2].calibration = default_plan(self.image.shape, self.items[2].box)
        self.items[2].calibration["size"] = [550,410]
        d = self.workspace()
        self.press(Qt.Key_3, True)
        self.assertEqual(d.active_scope, "batch")
        d.dimensions[0].setValue(430)
        height = d.dimensions[1]
        height.setFocus()
        height.selectAll()
        QTest.keyClicks(height, "387")
        self.press(Qt.Key_D)
        self.assertEqual((d.pose_index, d.plan["size"]), (1, [430,387]))
        d.views[1].setFocus()
        self.press(Qt.Key_D)
        self.assertEqual((d.pose_index, d.plan["size"]), (2, [550,410]))
        self.press(Qt.Key_D)
        self.assertEqual(d.pose_index, 2)
        self.press(Qt.Key_A)
        self.assertEqual(d.plan["size"], [430,387])
        self.press(Qt.Key_1, True)
        self.press(Qt.Key_A)
        self.assertEqual(d.pose_index, -1)
        self.press(Qt.Key_2, True)
        self.assertEqual((d.active_scope, d.pose_index), ("single",1))
        self.press(Qt.Key_H)
        self.assertFalse(d.show_boxes.isChecked())

    def test_custom_and_conflict(self):
        s = SettingsDialog(DEFAULT_SETTINGS, Path.cwd())
        self.addCleanup(s.deleteLater)
        self.assertEqual(s.tabs.count(), 5)
        self.assertEqual(s.key_tabs.count(), 4)
        s.shortcut_edits["plane_next"].setText("F7")
        keys = _validate_settings(s.values())["shortcuts"]
        self.assertEqual(keys["next_image"], "D")
        d = self.workspace(shortcuts=keys)
        d.scope.setCurrentIndex(1)
        d.views[0].setFocus()
        self.press(Qt.Key_D)
        self.assertEqual(d.pose_index, 0)
        self.press(Qt.Key_F7)
        self.assertEqual(d.pose_index, 1)
        for invalid in ("F7","Delete","Ctrl+Z"):
            s.shortcut_edits["plane_previous"].setText(invalid)
            with self.assertRaises(ValueError):
                s.values()

    def test_no_memory_and_legacy_settings(self):
        settings = deepcopy(DEFAULT_SETTINGS)
        del settings["perspective_preferences"]
        settings["shortcuts"] = {"previous_image":"F6"}
        config = _validate_settings(settings)
        self.assertEqual(config["shortcuts"]["plane_next"], "D")
        s = SettingsDialog(config, Path.cwd())
        self.addCleanup(s.deleteLater)
        s.keep_scope.setChecked(False)
        s.keep_size.setChecked(False)
        prefs = s.values()["perspective_preferences"]
        d = self.workspace(preferences=prefs)
        d.scope.setCurrentIndex(2)
        d.dimensions[0].setValue(333)
        d.following.click()
        self.assertNotEqual(d.plan["size"][0],333)
        s._clear_memory()
        self.assertIsNone(s.values()["perspective_preferences"]["size"])

    def test_successful_png_export_only(self):
        d = self.workspace()
        completed = []
        d.completed.connect(lambda scope, size: completed.append((scope, size)))
        d.scope.setCurrentIndex(2)
        d.dimensions[0].setValue(369)
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp)/"test.png")
            with patch.object(QFileDialog,"getSaveFileName",side_effect=[("",""),(path,"")]):
                d.export_image()
                self.assertFalse(completed)
                d.export_image()
                self.assertEqual(completed, [("batch",d.plan["size"])])
                self.assertTrue(Path(path).is_file())

    @patch("main.keyboard.Listener")
    def test_scope_size_survive_restart_and_cancel(self, _):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = AppController(self.app, root, deepcopy(DEFAULT_SETTINGS))
            c.show_main()
            try:
                e = c.editor
                e.set_workspace_image(self.image)
                e.annotations.extend(deepcopy(self.items))
                def complete():
                    d = self.app.activeModalWidget()
                    d.activateWindow()
                    self.app.processEvents()
                    d.scope.setCurrentIndex(2)
                    d.dimensions[0].setValue(360)
                    d.dimensions[1].setValue(270)
                    d.views[0].setFocus()
                    QTest.keyClick(d.views[0], Qt.Key_D)
                    QTest.keyClick(d.views[0], Qt.Key_Return, Qt.ControlModifier)
                    if d.isVisible():
                        d.reject()
                QTimer.singleShot(30,complete)
                e.open_perspective()
                prefs = _load_settings(root)["perspective_preferences"]
                self.assertEqual((prefs["scope"],prefs["size"]), ("batch",[360,270]))
                self.assertEqual(e.canvas.selected_box,1)
                new = AnnotationDialog(self.image, ["object"])
                self.addCleanup(new.deleteLater)
                new.plane_preferences = prefs.copy()
                new.annotations.extend(deepcopy(self.items))
                observed = []
                def inspect():
                    d = self.app.activeModalWidget()
                    observed.append((d.active_scope, d.plan["size"].copy()))
                    d.dimensions[0].setValue(111)
                    d.scope.setCurrentIndex(0)
                    d.reject()
                QTimer.singleShot(30,inspect)
                new.open_perspective()
                self.assertEqual(observed,[("batch",[360,270])])
                self.assertEqual(new.plane_preferences,prefs)
                self.assertFalse(any(a.calibration for a in new.annotations))
            finally:
                e.annotations.clear()
                e.edit_history.saved = deepcopy(e.edit_history.current)
                c.quit()
