import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2
import numpy as np
from PySide6.QtCore import QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

from annotation import Annotation
from dataset_config import dataset_root, prepare_export, publish_export
from dataset_dialog import DatasetConfigDialog
from main import AppController, DEFAULT_SETTINGS
from training_dialog import TrainingDialog

DETECT = "0 .5 .5 .8 .8"


class DatasetConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def sample(self, name, row=DETECT, prefix=""):
        image = self.root / prefix / "images" / name
        label = (self.root / prefix / "labels" / name).with_suffix(".txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        image.touch()
        if row is not None:
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text(row, encoding="utf-8")
        return image

    def export(self, task="detect", **kw):
        return prepare_export(self.root, ['车: #1 "测试"'], task, "data.yaml", False, False, **kw)

    def test_flat_lists_reproducible_disjoint_skip_missing_keep_empty(self):
        for i in range(4):
            self.sample(f"{i}.png")
        self.sample("empty.png", "")
        self.sample("missing.png", None)
        first = self.export()
        self.assertEqual(first.files, self.export().files)
        train, val = (set(first.files[k].splitlines()) for k in ("train.txt", "val.txt"))
        self.assertEqual((len(train), len(val)), (4, 1))
        self.assertFalse(train & val)
        self.assertIn("./images/empty.png", train | val)
        self.assertNotIn("./images/missing.png", train | val)
        config = dict(line.split(": ", 1) for line in first.files["data.yaml"].splitlines())
        self.assertEqual(json.loads(config["names"]), ['车: #1 "测试"'])
        self.assertEqual(json.loads(config["path"]), self.root.as_posix())
        self.assertIn("missing.png", "".join(self.export(include_missing=True).files.values()))
        self.assertFalse((self.root / "train.txt").exists())

    def test_split_first_valid_and_test(self):
        self.sample("a.jpg", prefix="train")
        image = self.sample("a.jpg", prefix="valid")
        self.sample("b.jpg", prefix="test")
        self.assertEqual(dataset_root(image.parent), self.root)
        files = self.export().files
        self.assertEqual(list(files), ["data.yaml"])
        self.assertIn('val: "valid/images"', files["data.yaml"])
        self.assertIn('test: "test/images"', files["data.yaml"])

    def test_images_first_pose_and_inconsistent_points(self):
        self.sample("train/a.jpg", DETECT + " .3 .4 2")
        self.sample("val/a.jpg", DETECT + " .2 .5 1")
        self.assertIn("kpt_shape: [1, 3]", self.export("pose").files["data.yaml"])
        self.sample("train/b.jpg", DETECT + " .3 .4 1 .5 .6 2")
        with self.assertRaisesRegex(ValueError, "关键点数量不一致"):
            self.export("pose")

    def test_segment_and_obb(self):
        for i in range(2):
            self.sample(f"{i}.png", "0 0 0 1 0 1 1 0 1")
        for task in ("segment", "obb"):
            self.assertIn("data.yaml", self.export(task).files)
        with self.assertRaisesRegex(ValueError, "格式不符"):
            self.export()

    def test_reject_bad_coordinates_or_ids(self):
        self.sample("train/a.jpg", "2 .3 .4 .5 .6")
        self.sample("val/a.jpg", "0 nan .5 .6 .7")
        with self.assertRaises(ValueError) as err:
            self.export()
        self.assertIn("类别 ID", str(err.exception))
        self.assertIn("坐标", str(err.exception))

    def test_keep_only_positive_in_training(self):
        self.sample("a.png", "")
        self.sample("b.png")
        result = self.export()
        self.assertIn("b.png", result.files["train.txt"])
        self.assertIn("验证集没有", result.summary)

    def test_reject_shared_stem(self):
        self.sample("a.jpg")
        self.sample("a.png")
        with self.assertRaisesRegex(ValueError, "共用标签"):
            self.export()

    def test_classes_only_and_rollback_on_external_change(self):
        plan = prepare_export(self.root, ["中文"], "detect", "", True, False)
        publish_export(plan, {"classes.txt": None})
        old = (self.root / "classes.txt").read_bytes()
        self.assertEqual(old.decode(), "中文\n")
        for i in range(2):
            self.sample(f"{i}.jpg")
        plan = prepare_export(self.root, ["new"], "detect", "data.yml", True, False)
        before = dict.fromkeys(plan.files)
        before["classes.txt"] = old
        (self.root / "data.yml").write_bytes(b"modified externally")
        with self.assertRaisesRegex(ValueError, "其他程序"):
            publish_export(plan, before)
        self.assertEqual((self.root / "classes.txt").read_bytes(), old)
        self.assertEqual((self.root / "data.yml").read_bytes(), b"modified externally")
        self.assertFalse((self.root / "train.txt").exists())
        self.assertFalse(list(self.root.glob("*.tmp")))


class DatasetInteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.files = []
        for folder in ("images", "labels"):
            (self.root / folder).mkdir()
        for i in range(2):
            image = self.root / "images" / f"{i}.png"
            image.write_bytes(cv2.imencode(".png", np.zeros((120, 120, 3), np.uint8))[1].tobytes())
            self.files.append(str(image))
            (self.root / "labels" / f"{i}.txt").write_text(DETECT + " .3 .4 2")

    def tearDown(self):
        for widget in QApplication.topLevelWidgets():
            widget.hide()
            widget.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_preview_overwrite_decline_and_training_entry(self):
        original = self.root / "data.yaml"
        original.write_bytes(b"original")
        dialog = DatasetConfigDialog(self.root, "pose", ["person"])
        dialog.check.click()
        self.assertTrue(dialog.worker.wait(5000))
        self.app.processEvents()
        self.assertTrue(dialog.write.isEnabled(), dialog.preview.toPlainText())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            dialog.write.click()
        self.assertEqual(original.read_bytes(), b"original")
        self.assertFalse((self.root / "train.txt").exists())
        dialog.names.setPlainText("new")
        self.assertFalse(dialog.write.isEnabled())
        dialog.check.click()
        self.assertTrue(dialog.worker.wait(5000))
        self.app.processEvents()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            dialog.write.click()
        self.assertEqual(dialog.result_path, original)
        trainer = TrainingDialog(self.root)
        clicks = []
        trainer.generate_requested.connect(lambda: clicks.append(True))
        next(b for b in trainer.findChildren(QPushButton) if b.text().startswith("生成配置")).click()
        self.assertEqual(clicks, [True])
        with patch("main.keyboard.Listener"):
            controller = AppController(self.app, self.root, deepcopy(DEFAULT_SETTINGS))
            controller.generated_config = (str(original), "pose")
            controller._apply_generated_config(trainer)
            self.assertEqual(trainer.data_edit.text(), str(original))
            self.assertEqual(trainer.task_combo.currentData(), "pose")
            controller.quit()

    @patch("main.keyboard.Listener")
    @patch("main.QMessageBox.question", return_value=QMessageBox.StandardButton.Discard)
    def test_save_all_deleted_last_pose_boxes_preserves_index(self, *_):
        settings = deepcopy(DEFAULT_SETTINGS)
        settings["last_task"] = "pose"
        controller = AppController(self.app, self.root, settings)
        controller.show_main()
        try:
            controller._import_dropped_images(self.files)
            for index in range(2):
                if index:
                    controller.navigate_image(1)
                canvas = controller.editor.canvas
                canvas.selected_box = 0
                canvas.selection_changed.emit(0)
                canvas.delete_selected()
            controller.save_all_edits()
            self.assertEqual(controller.image_index, 1)
            for label in (self.root / "labels").glob("*.txt"):
                self.assertFalse(label.read_bytes().strip())
        finally:
            controller.quit()

    @patch("main.keyboard.Listener")
    @patch("main.QMessageBox.question", return_value=QMessageBox.StandardButton.Discard)
    def test_unchanged_plain_image_saved_once(self, *_):
        image = self.root / "sample.png"
        image.write_bytes(Path(self.files[0]).read_bytes())
        controller = AppController(self.app, self.root, deepcopy(DEFAULT_SETTINGS))
        controller.show_main()
        try:
            controller._import_dropped_images([str(image)])
            editor = controller.editor
            editor.annotations.append(Annotation([5, 5, 60, 60]))
            editor.canvas.changed.emit()
            editor._request_save()
            editor._request_save()
            self.assertEqual(len(list((controller.last_sample_root / "images").glob("*"))), 1)
        finally:
            controller.quit()
