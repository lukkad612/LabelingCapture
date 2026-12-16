import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from annotation import Annotation
from dataset_config import prepare_export
from label_schema import validate_pose
from main import AppController, DEFAULT_SETTINGS
from modeling import check_pose_training
from perspective import PlaneMap, default_plan
from perspective_dialog import PerspectiveDialog
from rectified_export import project_annotations, save_rectified
from storage import encode_yolo_labels

BOX = "0 .5 .5 .9 .9"
XY = BOX + " .1 .1 .8 .1 .8 .8 .1 .8"
XYV = BOX + " .1 .1 2 .8 .1 2 .8 .8 2 .1 .8 2"


class PoseFormats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.img = np.zeros((201,301,3), np.uint8)
        self.quad = np.float32([[35,25],[260,30],[282,179],[21,172]])
        cv2.fillConvexPoly(self.img,self.quad.astype(int),(230,95,45))
        self.plan = default_plan(self.img.shape,source=self.quad)
        self.plan["size"] = [401,201]
        self.a = Annotation([10,10,290,190])
        self.controller = None
        for name,kw in (("main.keyboard.Listener", {}),
                        ("main.QMessageBox.question", {"return_value": QMessageBox.StandardButton.Discard}),
                        ("main.QMessageBox.warning", {})):
            mock = patch(name,**kw)
            obj = mock.start()
            self.addCleanup(mock.stop)
            if name.endswith("warning"):
                self.warning = obj

    def tearDown(self):
        if self.controller:
            self.controller.quit()
        for w in QApplication.topLevelWidgets():
            w.hide()
            w.deleteLater()
        QApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)

    def sample(self, split, text):
        for name in ("images","labels"):
            (self.root/name/split).mkdir(parents=True, exist_ok=True)
        image = self.root/"images"/split/"a.png"
        image.write_bytes(cv2.imencode(".png",self.img)[1].tobytes())
        label = self.root/"labels"/split/"a.txt"
        label.write_text(text,encoding="utf-8")
        return image,label

    def load(self, raw):
        file, label = self.sample("train", raw)
        opts = deepcopy(DEFAULT_SETTINGS)
        opts["last_task"]="pose"
        self.controller = AppController(self.app,self.root,opts)
        self.app.processEvents()
        self.controller._import_dropped_images([str(file)])
        return self.controller.editor, label

    def config(self, task="auto", root=None, **kwargs):
        return prepare_export(root or self.root, ["court"], task, "data.yaml", False, False, **kwargs)

    def test_empty_pose_does_not_replace_detection(self):
        e, f = self.load(BOX)
        e.annotations[0].box[0] += 1
        e.canvas.changed.emit()
        e._request_save()
        self.assertIn("没有训练关键点", self.warning.call_args.args[-1])
        self.assertTrue(e.edit_history.dirty)
        self.assertEqual(f.read_text(),BOX)

    def test_source_xy_four_corners_reload_and_undo(self):
        (self.root/"data.yaml").write_text("kpt_shape: [4, 2]\n")
        e,label = self.load(BOX)
        self.assertEqual((e.pose_count.value(),e.pose_dims.currentData()),(4,2))
        d = PerspectiveDialog(self.img,self.plan,e.annotations[0])
        d.convert_button.click()
        self.assertEqual(e.annotations[0].keypoints,[])
        e._apply_perspective(d,0)
        e._request_save()
        self.warning.assert_not_called()
        self.assertEqual(len(label.read_text().split()),13)
        self.controller.image_annotations.clear()
        self.controller._display_image(0,self.img)
        np.testing.assert_allclose(e.annotations[0].keypoints,self.quad,atol=.00001)
        e.pose_dims.setCurrentIndex(0)
        self.assertTrue(e.edit_history.dirty)
        e.undo()
        self.assertFalse(e.edit_history.dirty)
        self.assertEqual(e.pose_dims.currentData(),2)
        e.redo()
        e._request_save()
        self.assertEqual(len(label.read_text().split()),17)

    def test_missing_or_occluded_point_cannot_lose_visibility(self):
        for keys, visible in (([None],[0]), ([(23,45)],[1])):
            with self.assertRaisesRegex(ValueError,"XYV"):
                validate_pose([dict(keypoints=keys,keypoint_visibility=visible)],2)

    def test_count_guard_for_each_object(self):
        with self.assertRaisesRegex(ValueError,"目标 2"):
            validate_pose([dict(keypoints=[(0,0)]),dict(keypoints=[(0,0),(2,2)])],3)
        with self.assertRaisesRegex(ValueError,"应为 4"):
            validate_pose([dict(keypoints=[(0,0)])],3,4)

    def test_copy_enabled_controls_replace_confirmation_and_undo(self):
        self.plan.update(mode="fit")
        for key in ("src","dst"):
            self.plan[key].append([.4,.4])
        self.plan["enabled"].append(False)
        self.a.keypoints=[(55.,55.)]
        d=PerspectiveDialog(self.img,self.plan,self.a)
        d.copy_controls()
        self.assertEqual(d.pose.keypoints,self.a.keypoints)
        with patch.object(QMessageBox,"question",return_value=QMessageBox.StandardButton.Yes):
            d.copy_controls()
        np.testing.assert_allclose(d.pose.keypoints,self.quad)
        d.undo()
        self.assertEqual(d.pose.keypoints,self.a.keypoints)
        d.redo()
        self.assertEqual(len(d.pose.keypoints),4)
        self.assertEqual(self.a.keypoints,[(55.,55.)])

    def test_export_from_dialog_copies_unsaved_points_and_preserves_original(self):
        d=PerspectiveDialog(self.img,self.plan,self.a,pose_dims=2,pose_count=4)
        d.copy_controls()
        with patch.object(QFileDialog,"getExistingDirectory",return_value=str(self.root)), \
             patch.object(QMessageBox,"information"):
            d.sample_button.click()
            d.sample_button.click()
        self.warning.assert_not_called()
        out=self.root/"rectified_pose_4x2"
        labels=sorted((out/"labels").glob("*.txt"))
        self.assertEqual(len(labels),2)
        self.assertEqual(self.a.keypoints,[])
        rgb=cv2.imdecode(np.fromfile(out/"images"/(labels[0].stem+".png"),dtype=np.uint8),1)
        self.assertEqual(rgb.shape,(201,401,3))
        row=np.array(labels[0].read_text().split(),float)
        np.testing.assert_allclose(row[5:].reshape(-1,2)*[401,201],[[0,0],[400,0],[400,200],[0,200]],atol=.0001)
        self.assertIn("kpt_shape: [4, 2]",self.config(root=out).files["data.yaml"])

    def test_all_modes_project_boxes_points_masks_and_obb(self):
        for mode in ("rect","free","fit","mesh"):
            self.plan["mode"]=mode
            model=PlaneMap(self.plan,self.img.shape)
            a=Annotation([80,65,180,125],keypoints=[(130,95)],polygon=[(80,65),(180,65),(120,125)])
            for task in ("detect","pose","segment","obb"):
                with self.subTest(mode=mode,task=task):
                    rows,skipped,hidden=project_annotations(model,self.img.shape,[a],task)
                    self.assertEqual((skipped,hidden),(0,0))
                    raw=encode_yolo_labels(rows,task,*model.size)
                    self.assertTrue(raw)
                    if task=="pose":
                        np.testing.assert_allclose(rows[0]["keypoints"][0],model.map((130,95)))
                    if task=="segment":
                        self.assertGreaterEqual(len(rows[0]["polygon"]),3)

    def test_clipped_points_and_outside_boxes(self):
        self.a.keypoints=[(130,100),(1,1)]
        model=PlaneMap(self.plan,self.img.shape)
        rows,skipped,hidden=project_annotations(model,self.img.shape,[self.a,Annotation([0,0,5,5])],"pose")
        self.assertEqual((skipped,hidden),(1,1))
        self.assertIsNone(rows[0]["keypoints"][1])
        with self.assertRaisesRegex(ValueError,"XYV"):
            project_annotations(model,self.img.shape,[self.a],"pose",2)

    def test_config_and_preflight(self):
        for raw,d in ((XY,2),(XYV,3)):
            self.sample("train",raw)
            self.sample("val",raw)
            plan=self.config("pose")
            self.assertEqual(plan.task,"pose")
            self.assertIn(f"kpt_shape: [4, {d}]",plan.files["data.yaml"])
            data={"train":str(self.root/"images/train"),"val":str(self.root/"images/val"),
                  "names":["court"],"kpt_shape":[4,d]}
            check_pose_training(data)
            self.sample("val",BOX)
            with self.assertRaisesRegex(ValueError,"实际 5 列"):
                check_pose_training(data)
            with self.assertRaisesRegex(ValueError,"格式混用"):
                self.config()

    def test_ambiguous_rows_require_selection(self):
        for split in ("train","val"):
            self.sample(split,XY)
        with self.assertRaisesRegex(ValueError,"无法唯一识别"):
            self.config()
        self.assertEqual(self.config("pose",dimensions=2).task,"pose")
        (self.root/"data.yml").write_text("kpt_shape:\n- 4\n- 2\n")
        self.assertEqual(self.config().task,"pose")

    def test_auto_overrides_obsolete_pose_yaml_for_detection(self):
        for split in ("train","val"):
            self.sample(split,BOX)
        (self.root/"data.yaml").write_text("kpt_shape: [4, 2]\n")
        plan=self.config()
        self.assertEqual(plan.task,"detect")
        self.assertNotIn("kpt_shape",plan.files["data.yaml"])
        self.assertIn("原配置",plan.summary)
