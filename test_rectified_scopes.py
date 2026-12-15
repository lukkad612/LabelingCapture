import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2
import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from annotation import Annotation, AnnotationDialog
from perspective import default_plan
from perspective_dialog import PerspectiveDialog


class ScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.img = np.zeros((200, 480, 3), np.uint8)
        self.items = []
        for i, x in enumerate([40, 310]):
            b = [x, 40, x+100, 160]
            self.img[40:160,x:x+100,i] = 240
            plan = default_plan(self.img.shape, b)
            plan["size"] = [120+i*40, 120]
            self.items.append(Annotation(b, i, [(x+50, 100)],
                [(x,40),(x+100,40),(x+100,160),(x,160)], calibration=plan))

    def dialog(self, task="pose", box=None):
        p = default_plan(self.img.shape, box)
        p["size"] = [480, 200]
        d = PerspectiveDialog(self.img, p, annotations=self.items, task=task, classes=["A","B"])
        self.addCleanup(d.deleteLater)
        return d

    def test_whole_preview_all_tasks(self):
        for task in ("pose", "detect", "segment", "obb"):
            d = self.dialog(task)
            jobs, warnings = d._export_jobs()
            self.assertFalse(warnings)
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0][2], [1, 2])
            self.assertEqual([b["box"] for _, b in d.boxes], [r["box"] for r in jobs[0][1]])
            d.show_boxes.setChecked(False)
            self.assertEqual(d.boxes, [])
            self.assertEqual(d._export_jobs(), (jobs, warnings))

    def test_single_visible_neighbour_excluded(self):
        self.items[0].calibration = default_plan(self.img.shape)
        d = self.dialog()
        d.scope.setCurrentIndex(1)
        self.assertEqual(len(d.boxes), 2)
        jobs, warnings = d._export_jobs()
        self.assertEqual(jobs[0][2], [1])
        self.assertTrue(any("还可见 #2" in w for w in warnings))
        d.following.click()
        self.assertEqual(d._export_jobs()[0][0][2], [2])

    def test_batch_write_distinct_png_txt(self):
        d = self.dialog()
        d.scope.setCurrentIndex(2)
        d.dimensions[0].setValue(140)
        d.following.click()
        self.assertEqual(d.dimensions[0].value(), 160)
        d.previous.click()
        self.assertEqual(d.dimensions[0].value(), 140)
        with TemporaryDirectory() as tmp, patch.object(QMessageBox, "exec", return_value=QMessageBox.StandardButton.Yes), \
                patch.object(QMessageBox, "information"), patch.object(QMessageBox,"warning") as warning, \
                patch.object(QFileDialog,"getExistingDirectory",return_value=tmp):
            d.export_sample()
            warning.assert_not_called()
            root = Path(tmp)/"rectified_pose_1x3"
            labels = sorted((root/"labels").glob("*.txt"))
            self.assertEqual(len(labels), 2)
            for i, file in enumerate(labels):
                fields = file.read_text().split()
                self.assertEqual(len(fields), 8)
                self.assertEqual(int(fields[0]), i)
                self.assertAlmostEqual(float(fields[5]), .5, places=2)
                rgb = cv2.imdecode(np.fromfile(root/"images"/(file.stem+".png"),np.uint8),1)
                self.assertEqual(rgb.shape[:2], (120, 140+i*20))
                self.assertEqual(rgb[60,70,2-i], 240)
        self.assertEqual(self.items[0].calibration["size"], [120,120])

    def test_preflight_cancel_and_missing_ids(self):
        d = self.dialog(box=self.items[0].box)
        jobs, warnings = d._export_jobs()
        self.assertEqual(jobs[0][2], [1])
        self.assertIn("#2", warnings[0])
        with patch.object(QMessageBox,"exec",return_value=QMessageBox.StandardButton.No), \
                patch.object(QFileDialog,"getExistingDirectory") as choose:
            d.export_sample()
            choose.assert_not_called()

    def test_invalid_and_default_targets(self):
        self.items[0].calibration = None
        self.items[1].keypoints = []
        d = self.dialog()
        d.scope.setCurrentIndex(2)
        jobs, warnings = d._export_jobs()
        self.assertEqual([j[2] for j in jobs], [[1]])
        self.assertIn("初始范围：#1", warnings[0])
        self.assertIn("跳过 #2", warnings[1])

    def test_staged_changes_and_undo_are_isolated(self):
        original = deepcopy(self.items)
        d = self.dialog()
        d.scope.setCurrentIndex(2)
        d.dimensions[0].setValue(144)
        d.pose.keypoints[0] = (70, 85)
        d.following.click()
        d.dimensions[0].setValue(210)
        d.undo()
        self.assertEqual(d.plan["size"][0], 160)
        d.pose.keypoints[0] = (360, 85)
        d.scope.setCurrentIndex(0)
        self.assertEqual(d.plan["size"], [480,200])
        self.assertEqual(self.items, original)
        editor = AnnotationDialog(self.img, ["A","B"], initial_task="pose")
        self.addCleanup(editor.deleteLater)
        editor.annotations.extend(deepcopy(self.items))
        editor._apply_perspective(d,-1)
        self.assertEqual([a.keypoints[0][1] for a in editor.annotations], [85,85])
        self.assertEqual(editor.annotations[0].calibration["size"][0], 144)

    def test_batch_progress_and_real_confirmation_cancel(self):
        from PySide6.QtCore import QTimer
        self.items = deepcopy(self.items) + deepcopy(self.items) + deepcopy(self.items)
        d = self.dialog()
        d.scope.setCurrentIndex(2)
        messages = []

        def cancel():
            report = self.app.activeModalWidget()
            if isinstance(report, QMessageBox):
                messages.append(report.text())
                report.button(QMessageBox.StandardButton.No).click()

        with patch.object(QFileDialog, "getExistingDirectory") as choose:
            QTimer.singleShot(80, cancel)
            d.export_sample()
            choose.assert_not_called()
        self.assertIn("6/6", messages[0])

    def test_hidden_point_preflight_xyv_and_xy(self):
        self.items[0].keypoints.append((450,180))
        self.items[1].keypoints.append((365,95))
        d = self.dialog()
        d.scope.setCurrentIndex(2)
        jobs, warnings = d._export_jobs()
        self.assertEqual(len(jobs), 2)
        self.assertEqual(jobs[0][1][0]["keypoint_visibility"], [2,0])
        self.assertIn("越界关键点", warnings[0])
        d.pose_dims = 2
        jobs, warnings = d._export_jobs()
        self.assertEqual(len(jobs), 1)
        self.assertIn("跳过 #1", warnings[0])

    @patch("main.keyboard.Listener")
    @patch("main.QMessageBox.question", return_value=QMessageBox.StandardButton.Discard)
    @patch("main.QMessageBox.warning")
    def test_apply_both_reload_source_sidecar(self, warning, *_):
        from main import AppController, DEFAULT_SETTINGS
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"image").mkdir()
            (root/"lab").mkdir()
            path = root/"image/test.png"
            path.write_bytes(cv2.imencode(".png",self.img)[1].tobytes())
            (root/"lab/test.txt").write_text("0 .2 .5 .2 .6\n1 .75 .5 .2 .6\n")
            settings = deepcopy(DEFAULT_SETTINGS)
            settings.update(last_task="pose", classes=["A","B"])
            controller = AppController(self.app,root,settings)
            controller.show_main()
            try:
                controller._import_dropped_images([str(root)])
                e = controller.editor
                d = PerspectiveDialog(self.img,default_plan(self.img.shape),
                    task="pose",annotations=e.annotations,classes=["A","B"])
                self.addCleanup(d.deleteLater)
                d.scope.setCurrentIndex(2)
                for i in range(2):
                    d.target.setCurrentIndex(i)
                    d.dimensions[0].setValue(320+i*160)
                    d.copy_controls()
                e._apply_perspective(d,-1)
                e._request_save()
                warning.assert_not_called()
                controller.image_annotations.clear()
                controller._display_image(0,self.img)
                self.assertEqual([a.calibration["size"][0] for a in e.annotations],[320,480])
                self.assertEqual([len(a.keypoints) for a in e.annotations],[4,4])
            finally:
                controller.quit()

    def test_batch_every_task(self):
        for task in ("detect","segment","obb","pose"):
            d = self.dialog(task)
            d.scope.setCurrentIndex(2)
            jobs, warnings = d._export_jobs()
            self.assertFalse(warnings)
            self.assertEqual([j[2] for j in jobs], [[1],[2]])
