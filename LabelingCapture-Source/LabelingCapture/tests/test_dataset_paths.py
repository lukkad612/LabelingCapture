import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2
import numpy as np
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from annotation import Annotation
from dataset_config import dataset_root, import_paths, prepare_export
from main import AppController, DEFAULT_SETTINGS
from modeling import prepare_training_paths, check_pose_training


class DatasetPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "数据 集"
        self.pixels = cv2.imencode(".png", np.zeros((100, 100, 3), np.uint8))[1].tobytes()

    def sample(self, images, labels, name="a", x=".5"):
        image = self.root / images / (name + ".png")
        label = self.root / labels / (name + ".txt")
        for p in (image, label):
            p.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(self.pixels)
        label.write_text(f"0 {x} .5 .2 .2")
        return image, label

    def test_split_first(self):
        a, b = self.sample("train/image", "train/lab")
        c, d = self.sample("val/image", "val/lab")
        self.assertEqual(import_paths([self.root])[1], {str(a): b, str(c): d})
        self.assertEqual(import_paths([self.root / "train"])[0], [str(a)])
        self.assertEqual(dataset_root(a.parent), self.root)
        config = prepare_export(a.parent, ["x"], "detect", "data.yaml", False, False)
        self.assertIn('val: "val/image"', config.files["data.yaml"])

    def test_kind_first(self):
        a, b = self.sample("image/train", "lab/train", "子目录/a")
        c, d = self.sample("image/val", "lab/val", "子目录/a")
        self.assertEqual(import_paths([self.root, a, a.parent])[1], {str(a): b, str(c): d})
        self.assertEqual(import_paths([self.root / "image/train"])[0], [str(a)])
        config = prepare_export(a.parent, ["x"], "detect", "data.yaml", False, False)
        self.assertIn('train: "image/train"', config.files["data.yaml"])

    def test_train_only_and_manifest(self):
        self.sample("train/image", "train/lab")
        self.sample("train/image", "train/lab", "b")
        root = self.root / "train"
        plan = prepare_export(root, ["x"], "detect", "data.yaml", False, False)
        self.assertEqual(plan.root, root)
        manifest = root / "train.txt"
        manifest.write_text(plan.files["train.txt"])
        data = prepare_training_paths({"train": str(manifest)}, self.root / "temp")
        self.assertTrue((Path(data["train"]) / "00000000.png").is_file())
        self.assertTrue((self.root / "temp/labels/train/00000000.txt").is_file())

    def test_missing_and_conflict(self):
        image, label = self.sample("image", "lab")
        label.unlink()
        self.assertEqual(import_paths([image])[1][str(image)], label)
        self.sample("image", "labels")
        self.assertEqual(import_paths([image])[1][str(image)], self.root / "labels/a.txt")
        label.touch()
        with self.assertRaises(ValueError):
            import_paths([self.root])

    def test_pose_checks_lab(self):
        image, _ = self.sample("train/image", "train/lab")
        with self.assertRaisesRegex(ValueError, "a.txt"):
            check_pose_training({"train": str(image.parent), "kpt_shape": [4, 2], "nc": 1})

    def test_standard_unchanged(self):
        image, _ = self.sample("images/train", "labels/train")
        data = {"train": str(image.parent)}
        self.assertEqual(prepare_training_paths(data, self.root / "temp"), data)
        self.assertFalse((self.root / "temp").exists())

    @patch("main.keyboard.Listener")
    @patch("main.QMessageBox.question", return_value=QMessageBox.StandardButton.Discard)
    def test_folder_drop_save_original(self, *_):
        image, label = self.sample("train/image", "train/lab")
        _, other = self.sample("val/image", "val/lab", x=".3")
        before = other.read_bytes()
        controller = AppController(self.app, self.root.parent, deepcopy(DEFAULT_SETTINGS))
        controller.show_main()
        try:
            editor = controller.editor
            mime = QMimeData()
            mime.setUrls([QUrl.fromLocalFile(str(p)) for p in (self.root, image)])
            event = QDropEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime,
                               Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            editor.dropEvent(event)
            self.assertTrue(event.isAccepted())
            self.assertEqual(len(controller.image_files), 2)
            self.assertEqual(editor.source_label_path, label)
            self.assertEqual(len(editor.annotations), 1)
            editor.annotations.append(Annotation([5, 5, 20, 20]))
            editor.canvas.changed.emit()
            editor._request_save()
            self.assertEqual(len(label.read_text().splitlines()), 2)
            self.assertEqual(other.read_bytes(), before)
        finally:
            controller.quit()
