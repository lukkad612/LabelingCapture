import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QPlainTextEdit, QScrollArea

from guide_dialog import GuideDialog, SCENES, CAPTIONS
from main import AppController, DEFAULT_SETTINGS
from perspective import default_plan
from perspective_dialog import PerspectiveDialog
from storage import load_pose_details

ROOT = Path(__file__).resolve().parents[1]


class GuideAndProtectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.image = np.zeros((130, 210, 3), np.uint8)
        self.controller = None
        for target, kwargs in (("main.keyboard.Listener", {}),
                               ("main.QMessageBox.warning", {}),
                               ("main.QMessageBox.question", {"return_value": QMessageBox.StandardButton.Discard})):
            mock = patch(target, **kwargs)
            obj = mock.start()
            self.addCleanup(mock.stop)
            if target.endswith("warning"):
                self.warning = obj

    def tearDown(self):
        if self.controller:
            self.controller.quit()
        for widget in QApplication.topLevelWidgets():
            widget.hide()
            widget.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def open_source(self, task, raw):
        file = str(self.root / "court.png")
        Path(file).write_bytes(cv2.imencode(".png", self.image)[1].tobytes())
        label = self.root / "court.txt"
        label.write_bytes(raw)
        other = str(self.root / "next.png")
        Path(other).write_bytes(Path(file).read_bytes())
        settings = deepcopy(DEFAULT_SETTINGS)
        settings["last_task"] = task
        c = self.controller = AppController(self.app, self.root, settings)
        # Let the controller's queued startup run before exercising the editor.
        self.app.processEvents()
        self.assertIsNotNone(c.editor)
        c._set_image_files([file, other], {file: label, other: self.root / "next.txt"})
        self.assertEqual(len(c.editor.annotations), 1)
        return c.editor, label

    def test_all_topics_have_offline_images_and_fit(self):
        self.assertEqual(set(SCENES), set(CAPTIONS))
        d = GuideDialog(ROOT / "picture/guider.jpg")
        d.resize(760, 646)
        d.show()
        for name in SCENES:
            with self.subTest(name=name):
                d.show_scene(name)
                self.app.processEvents()
                self.assertTrue(d.figure.isVisible())
                self.assertFalse(d.figure.pixmap.isNull())
                self.assertIn(CAPTIONS[name], d.caption.text())
                self.assertEqual(d.scroll.horizontalScrollBar().maximum(), 0)
                self.assertTrue(all(b.isVisible() for b in d.buttons[:len(d.options)]))
        d.resize(570, 412)
        d.show_scene("paired_pose")
        self.app.processEvents()
        self.assertGreater(d.scroll.verticalScrollBar().maximum(), 0)
        self.assertEqual(d.scroll.horizontalScrollBar().maximum(), 0)

    def test_guide_zoom_and_local_license(self):
        d = GuideDialog(ROOT / "picture/guider.jpg")
        d.show_scene("pairs")
        d.show()
        results = []

        def inspect():
            modal = QApplication.activeModalWidget()
            if modal:
                text = modal.findChild(QPlainTextEdit)
                if text:
                    results.append(text.toPlainText())
                else:
                    scroll = modal.findChild(QScrollArea)
                    results.append(scroll.widget().size() if scroll else None)
                modal.close()

        QTimer.singleShot(0, inspect)
        d.figure.click()
        link = next(l for l in d.findChildren(QLabel) if 'href="license"' in l.text())
        QTimer.singleShot(0, inspect)
        link.linkActivated.emit("license")
        self.assertEqual(results[0], d.figure.pixmap.size())
        self.assertIn("GNU AFFERO GENERAL PUBLIC LICENSE", results[1])
        self.assertIn("13. Remote Network Interaction", results[1])
        self.assertEqual(d.title.text(), SCENES["pairs"][0])

    def test_missing_images_keep_text_navigation(self):
        d = GuideDialog(self.root / "missing.jpg")
        d.show()
        d.choose(0)
        self.assertFalse(d.figure.isVisible())
        self.assertFalse(d.caption.isVisible())
        self.assertTrue(d.dialogue.isVisible())
        self.assertEqual(d.title.text(), SCENES["dataset"][0])

    def test_noop_save_keeps_bom_precision_and_format(self):
        raw = b"\xef\xbb\xbf0   .505123456789 0.5 .8 .8\r\n"
        e, label = self.open_source("detect", raw)
        with patch("main.save_source_label") as write:
            e._request_save()
            write.assert_not_called()
        self.assertEqual(label.read_bytes(), raw)
        self.warning.assert_not_called()
        e.annotations[0].box[0] += 1
        e.canvas.changed.emit()
        e._request_save()
        self.assertNotEqual(label.read_bytes(), raw)
        self.assertFalse(e.edit_history.dirty)

    def test_pose_noop_and_external_conflict_after_paging(self):
        raw = b"0 .5 .5 .8 .8 .1 .5 2\n"
        e, label = self.open_source("pose", raw)
        side = label.with_suffix(".pose.json")
        e._request_save()
        self.assertFalse(side.exists())
        self.assertEqual(label.read_bytes(), raw)
        e.annotations[0].keypoints[0] = (54., 32.)
        e.canvas.changed.emit()
        self.controller.navigate_image(1)
        side.write_bytes(b'{"annotations":[]}')
        self.assertFalse(self.controller._confirm_pending_edits(save_all=True))
        self.assertEqual(self.controller.image_index, 1)
        self.assertEqual(label.read_bytes(), raw)
        self.assertEqual(side.read_bytes(), b'{"annotations":[]}')
        self.assertIn(".pose.json", self.warning.call_args.args[-1])
        self.controller.navigate_image(-1)
        self.assertTrue(e.edit_history.dirty)
        self.assertEqual(e.annotations[0].keypoints[0], (54., 32.))

    def test_own_pose_writes_can_be_saved_again(self):
        e, label = self.open_source("pose", b"0 .5 .5 .8 .8 .1 .5 2\n")
        for closed in (False, True):
            e.annotations[0].pose_closed = closed
            e.canvas.changed.emit()
            e._request_save()
            self.assertFalse(e.edit_history.dirty)
            info = load_pose_details(label, label.read_bytes(), 1)
            self.assertEqual(info[0]["pose_closed"], closed)
        self.warning.assert_not_called()

    def test_external_label_change_warns_even_without_edits(self):
        e, label = self.open_source("detect", b"0 .5 .5 .8 .8\n")
        label.write_bytes(b"0 .4 .5 .6 .6\n")
        e._request_save()
        self.assertIn("其他程序", self.warning.call_args.args[-1])
        self.assertEqual(label.read_bytes(), b"0 .4 .5 .6 .6\n")

    def test_release_without_move_event_and_click_without_motion(self):
        p = default_plan(self.image.shape)
        d = PerspectiveDialog(self.image, p)
        d.show()
        self.app.processEvents()
        v = d.views[0]
        start = v.screen_point(d.pairs[0][0]).toPoint()
        end = start + QPoint(28, 20)
        QTest.mousePress(v, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseRelease(v, Qt.MouseButton.LeftButton, pos=end)
        np.testing.assert_allclose(d.pairs[0][0], v.pixel(end))
        changed = deepcopy(d.plan)
        QTest.mouseClick(v, Qt.MouseButton.LeftButton, pos=end + QPoint(2, 1))
        self.assertEqual(d.plan, changed)
        d.undo()
        self.assertEqual(d.plan, p)
