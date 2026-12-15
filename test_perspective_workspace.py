import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from annotation import Annotation, AnnotationDialog
from guide_dialog import SCENES
from main import AppController, DEFAULT_SETTINGS
from perspective import default_plan, PlaneMap, validate_plan
from perspective_dialog import PerspectiveDialog
from storage import load_pose_details


def sample_plan(mode="rect"):
    data = default_plan((101,201,3))
    data.update(mode=mode,size=[401,201])
    return data


def add_pair(plan,source,target):
    plan["src"].append(source)
    plan["dst"].append(target)
    plan["enabled"].append(True)


class MapTests(unittest.TestCase):
    def test_projective_roundtrip_and_rect_lock(self):
        plan = sample_plan()
        plan["src"] = [[.2,.1],[.86,.2],[.98,.91],[.02,.8]]
        plan["dst"][0] = [.1,.05]
        model = PlaneMap(plan,(101,201))
        np.testing.assert_allclose(model.map((40,10)),[0,0],atol=1e-5)
        plan["mode"] = "free"
        model = PlaneMap(plan,(101,201))
        np.testing.assert_allclose(model.map((40,10)),[40,10],atol=1e-5)
        for p in ((55,10),(109,63),(171,77)):
            np.testing.assert_allclose(model.map(model.map(p),True),p,atol=1e-5)

    def test_fit_reports_outlier_and_respects_disabled(self):
        plan = sample_plan("fit")
        for p in ([.25,.35],[.7,.5],[.64,.8],[.4,.5]):
            add_pair(plan,p,p)
        add_pair(plan,[.3,.8],[.9,.26])
        model = PlaneMap(plan,(101,201))
        self.assertNotIn(8,model.inliers)
        self.assertGreater(model.errors[8],100)
        np.testing.assert_allclose(model.map((45,33)),[90,66],atol=1e-4)
        plan["enabled"][8] = False
        self.assertNotIn(8,PlaneMap(plan,(101,201)).errors)

    def test_mesh_pixel_render_and_exact_inverse(self):
        plan = sample_plan("mesh")
        add_pair(plan,[.5,.5],[.6,.35])
        model = PlaneMap(plan,(101,201))
        self.assertEqual(len(model.faces),4)
        np.testing.assert_allclose(model.map((100,50)),[240,70],atol=.001)
        for point in ((10,50),(100,71),(141,49),(117,2),(100,50)):
            np.testing.assert_allclose(model.map(model.map(point),True),point,atol=.001)
        self.assertIsNone(model.map((-5,20)))
        self.assertIsNone(model.map((403,3),True))
        image = np.zeros((101,201,3),np.uint8)
        image[49:52,99:102] = 255
        out = model.warp(image)
        self.assertEqual(out.shape,(201,401,3))
        self.assertTrue((out[70,240]==255).all())
        self.assertFalse((out[100,200]==255).all())

    def test_invalid_mesh_quad_and_template(self):
        for mode in ("mesh","free","rect"):
            p = sample_plan(mode)
            p["src"][0],p["src"][1] = p["src"][1],p["src"][0]
            with self.assertRaises(ValueError):
                PlaneMap(p,(101,201))
        for k,value in (("size",[1,100]),("mode","bad"),("enabled",[True]*3),
                        ("src",[[float("nan"),0]]*4),("dst",[[0,1.5]]*4)):
            p = sample_plan()
            p[k] = value
            with self.assertRaises(ValueError):
                validate_plan(p)

    def test_output_and_preview_sizes_are_independent(self):
        p = sample_plan()
        p["size"] = [50,100]
        m = PlaneMap(p,(101,201))
        im = np.zeros((101,201,3),np.uint8)
        self.assertEqual(m.warp(im).shape[:2],(100,50))
        self.assertEqual(m.warp(im,preview=True).shape[:2],(1280,640))

    def test_guide_links(self):
        self.assertIn("perspective",[key for _,key in SCENES["welcome"][2]])
        for _,_,choices in SCENES.values():
            for _,dest in choices:
                if dest:
                    self.assertIn(dest,SCENES)


class WorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = np.zeros((101,201,3),np.uint8)
        self.image[:,:,0] = 70
        self.original = Annotation([10,10,190,90],keypoints=[(50.,50.)])
        self.d = PerspectiveDialog(self.image,sample_plan(),self.original)
        self.d.resize(1020,710)
        self.d.show()
        self.app.processEvents()

    def tearDown(self):
        for w in QApplication.topLevelWidgets():
            w.hide()
            w.deleteLater()
        QApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)

    def drag(self,view,start,end):
        QTest.mousePress(view,Qt.MouseButton.LeftButton,pos=view.screen_point(start).toPoint())
        p = view.screen_point(end)
        QApplication.sendEvent(view,QMouseEvent(QEvent.Type.MouseMove,p,p,Qt.MouseButton.NoButton,
                                                Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier))
        QTest.mouseRelease(view,Qt.MouseButton.LeftButton,pos=p.toPoint())

    def test_drag_adjust_lock_and_history(self):
        d = self.d
        self.drag(d.views[0],(0,0),(20,10))
        np.testing.assert_allclose(d.pairs[0][0],[20,10],atol=.001)
        self.drag(d.views[1],(0,0),(30,30))
        np.testing.assert_allclose(d.pairs[1][0],[0,0])
        d.undo()
        np.testing.assert_allclose(d.pairs[0][0],[0,0])
        d.redo()
        np.testing.assert_allclose(d.pairs[0][0],[20,10],atol=.001)
        QTest.mouseClick(d.views[0],Qt.MouseButton.LeftButton,pos=d.views[0].screen_point((20,10)).toPoint())
        QTest.keyClick(d.views[0],Qt.Key.Key_Right)
        self.assertAlmostEqual(d.pairs[0][0,0],21)

    def test_advanced_resize_does_not_reset_target(self):
        d = self.d
        d.mode.setCurrentIndex(1)
        d.table.item(0,4).setText("20")
        d.table.item(0,5).setText("15")
        saved = deepcopy(d.plan["dst"])
        d.dimensions[0].setValue(801)
        d.dimensions[1].setValue(601)
        self.assertEqual(d.plan["dst"],saved)
        np.testing.assert_allclose(d.pairs[1][0],(40,45))
        d.ratio.setCurrentIndex(d.ratio.findText("16:9"))
        d.dimensions[0].setValue(1280)
        self.assertEqual(d.plan["size"],[1280,720])

    def test_real_pair_click_toggle_remove_and_invalid_guard(self):
        d = self.d
        d.mode.setCurrentIndex(2)
        d.tools["pair"].click()
        for i,p in enumerate([(120,40),(240,80)]):
            v=d.views[i]
            QTest.mouseClick(v,Qt.MouseButton.LeftButton,pos=v.screen_point(p).toPoint())
            self.assertEqual(d.apply_button.isEnabled(),bool(i))
        self.assertEqual(d.table.rowCount(),5)
        self.assertEqual(len(d.pose.keypoints),1)
        d.table.item(4,0).setCheckState(Qt.CheckState.Unchecked)
        self.assertFalse(d.plan["enabled"][4])
        d.table.item(0,0).setCheckState(Qt.CheckState.Unchecked)
        self.assertFalse(d.apply_button.isEnabled())
        self.assertIsNone(d.model)
        d.undo()
        d.select(4)
        d.remove()
        self.assertEqual(len(d.plan["src"]),4)
        d.undo()
        self.assertEqual(len(d.plan["src"]),5)

    def test_right_edit_original_coordinates_and_undo_cancel(self):
        d=self.d
        d.tools["pose"].click()
        self.app.processEvents()
        v=d.views[1]
        self.drag(v,(100,100),(120,130))
        np.testing.assert_allclose(d.pose.keypoints[0],[60,65],atol=1e-4)
        QTest.mouseClick(v,Qt.MouseButton.LeftButton,pos=v.screen_point((280,90)).toPoint())
        np.testing.assert_allclose(d.pose.keypoints[1],[140,45],atol=1)
        d.undo()
        self.assertEqual(d.tool,"pose")
        self.assertEqual(len(d.pose.keypoints),1)
        d.remove()
        d.select(0)
        d.remove()
        self.assertIsNone(d.pose.keypoints[0])
        d.add_key(0,(15,22))
        self.assertEqual(d.pose.keypoints,[(15,22)])
        d.reject()
        self.assertEqual(self.original.keypoints,[(50.,50.)])

    def test_linked_crosshair_and_independent_zoom(self):
        a,b = self.d.views
        p = a.screen_point((75,64))
        QApplication.sendEvent(a,QMouseEvent(QEvent.Type.MouseMove,p,p,Qt.MouseButton.NoButton,
                                              Qt.MouseButton.NoButton,Qt.KeyboardModifier.NoModifier))
        np.testing.assert_allclose(b.cross,(150,128))
        QApplication.sendEvent(a,QWheelEvent(p,p,QPoint(),QPoint(0,120),Qt.MouseButton.NoButton,
                               Qt.KeyboardModifier.NoModifier,Qt.ScrollPhase.ScrollUpdate,False))
        self.assertGreater(a.zoom,1)
        self.assertEqual(b.zoom,1)
        np.testing.assert_allclose(b.cross,(150,128))
        QTest.mousePress(a,Qt.MouseButton.MiddleButton,pos=QPoint(150,150))
        QTest.mouseMove(a,QPoint(175,155))
        QTest.mouseRelease(a,Qt.MouseButton.MiddleButton,pos=QPoint(175,155))
        self.assertEqual(b.pan,QPointF())
        a.fit()
        self.assertEqual(a.zoom,1)

    def test_template_reload_and_clean_png(self):
        d=self.d
        d.mode.setCurrentIndex(3)
        d.pair_click(0,(100,50))
        d.pair_click(1,(220,105))
        plan=deepcopy(d.plan)
        path=self.root/"校正.json"
        with patch("perspective_dialog.QFileDialog.getSaveFileName",return_value=(str(path),"")):
            d.save_template()
        d.reset_full()
        with patch("perspective_dialog.QFileDialog.getOpenFileName",return_value=(str(path),"")):
            d.load_template()
        self.assertEqual(d.plan,plan)
        out=self.root/"result.png"
        with patch("perspective_dialog.QFileDialog.getSaveFileName",return_value=(str(out),"")):
            d.export_image()
        image=cv2.imdecode(np.frombuffer(out.read_bytes(),np.uint8),1)
        self.assertEqual(image.shape,(201,401,3))
        self.assertTrue(np.all(image==[0,0,70]))

    def test_launch_from_every_task_and_isolate_cancel(self):
        for task in ["detect","segment","pose"]:
            e=AnnotationDialog(self.image,["object"],initial_task=task)
            opened=[]
            def close():
                w = self.app.activeModalWidget()
                opened.append(isinstance(w,PerspectiveDialog))
                if w:
                    w.reject()
            QTimer.singleShot(30,close)
            e.perspective_button.click()
            self.assertEqual(opened,[True])
            self.assertFalse(e.edit_history.dirty)
            self.assertIsNone(e.edit_history.perspective_plan)
            e.deleteLater()

    @patch("main.keyboard.Listener")
    @patch("main.QMessageBox.question", return_value=QMessageBox.StandardButton.Discard)
    def test_pose_apply_source_save_and_reopen(self,*_):
        settings=deepcopy(DEFAULT_SETTINGS)
        settings["last_task"]="pose"
        c=AppController(self.app,self.root,settings)
        c.show_main()
        try:
            for folder in ("images","labels"):
                (self.root/folder).mkdir()
            image=self.root/"images/test.png"
            label=self.root/"labels/test.txt"
            image.write_bytes(cv2.imencode(".png",self.image)[1].tobytes())
            label.write_text("0 .5 .5 .9 .8 .2 .3 2\n")
            c._import_dropped_images([str(image)])
            e=c.editor
            def edit():
                w=self.app.activeModalWidget()
                w.mode.setCurrentIndex(2)
                w.tools["pose"].click()
                w.add_key(1,w.model.map((101,42)))
                w.apply_button.click()
            QTimer.singleShot(50,edit)
            e.perspective_button.click()
            self.assertTrue(e.edit_history.dirty)
            self.assertEqual(len(e.annotations[0].keypoints),2)
            e.undo()
            self.assertIsNone(e.annotations[0].calibration)
            e.redo()
            e._request_save()
            self.assertFalse(e.edit_history.dirty)
            values=list(map(float,label.read_text().split()))
            np.testing.assert_allclose(values[-3:],[101/201,42/101,2],atol=1e-6)
            self.assertEqual(load_pose_details(label,label.read_bytes(),1)[0]["calibration"]["mode"],"fit")
            c.image_annotations.clear()
            c._display_image(0,c._read_image(str(image)))
            self.assertEqual(e.annotations[0].calibration["mode"],"fit")
            np.testing.assert_allclose(e.annotations[0].keypoints[-1],[101,42],atol=1e-4)
        finally:
            c.quit()
    @patch("main.keyboard.Listener")
    @patch("main.QMessageBox.question",return_value=QMessageBox.StandardButton.Discard)
    def test_new_sample_mesh_metadata_and_reimport(self,*_):
        import json
        settings = deepcopy(DEFAULT_SETTINGS)
        settings["last_task"] = "pose"
        c = AppController(self.app,self.root,settings)
        c.show_main()
        try:
            path = self.root / "capture.png"
            path.write_bytes(cv2.imencode(".png",self.image)[1].tobytes())
            c._import_dropped_images([str(path)])
            e = c.editor
            e.annotations.append(deepcopy(self.original))
            e.canvas.selected_box = 0
            e.canvas.selection_changed.emit(0)
            e.canvas.changed.emit()
            self.d.mode.setCurrentIndex(3)
            self.d.pair_click(0,(100,50))
            self.d.pair_click(1,(210,110))
            e._apply_perspective(self.d,0)
            e._request_save()
            root = c.last_sample_root
            data = json.loads(next((root/"meta").glob("*.json")).read_text(encoding="utf8"))
            self.assertIsNone(data["perspective"]["homography"])
            self.assertEqual(data["annotations"][0]["calibration"]["mode"],"mesh")
            c._import_dropped_images([str(next((root/"images").glob("*.png")))])
            self.assertEqual(e.annotations[0].calibration,self.d.plan)
        finally:
            c.quit()

    def test_grid_outside_hull_refuses_keypoint(self):
        d = self.d
        d.mode.setCurrentIndex(3)
        d.table.item(0,4).setText("100")
        d.table.item(0,5).setText("50")
        d.set_tool("pose")
        d.add_key(1,(2.,2.))
        self.assertEqual(len(d.pose.keypoints),1)
        self.assertIn("网格",d.status.text())

    def test_disabled_until_import_and_image_template_reuse(self):
        e=AnnotationDialog(self.image,["object"])
        e.set_workspace_image(None)
        self.assertFalse(e.perspective_button.isEnabled())
        e.set_workspace_image(self.image)
        self.assertTrue(e.perspective_button.isEnabled())
        whole=PerspectiveDialog(self.image,sample_plan("free"))
        e._apply_perspective(whole,-1)
        self.assertFalse(e.edit_history.dirty)
        self.assertEqual(e.edit_history.perspective_plan,whole.plan)
        self.assertFalse(whole.tools["pose"].isEnabled())
