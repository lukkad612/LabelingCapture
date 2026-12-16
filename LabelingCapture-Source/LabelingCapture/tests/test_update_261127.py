import os, tempfile, unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import cv2, numpy as np
from PySide6.QtCore import QEvent, QMimeData, QUrl, Qt, QPoint
from PySide6.QtGui import QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox
from annotation import AnnotationDialog, _closed_edges
from main import AppController, DEFAULT_SETTINGS
from storage import load_pose_details

class Update1127Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.app=QApplication.instance() or QApplication([])
 def tearDown(self):
  for w in QApplication.topLevelWidgets():
   w.hide();w.deleteLater()
  QApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)
 def test_dragged_images_filters_remote_and_preserves_order(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp); image=root/"测试 image.png";image.write_bytes(cv2.imencode(".png",np.zeros((80,80,3),np.uint8))[1].tobytes())
   text=root/"notes.txt";text.write_text("ignore")
   d=AnnotationDialog(np.zeros((80,80,3),np.uint8),["person"])
   mime=QMimeData();mime.setUrls([QUrl.fromLocalFile(str(image)),QUrl("https://example.org/a.png"),QUrl.fromLocalFile(str(text)),QUrl.fromLocalFile(str(image))])
   received=[];d.images_dropped.connect(received.append)
   event=QDropEvent(QPoint(10,10).toPointF(),Qt.DropAction.CopyAction,mime,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
   d.dropEvent(event)
   self.assertTrue(event.isAccepted());self.assertEqual(received,[[str(image)]])
 def test_continuous_add_near_corner_does_not_drag_perspective(self):
  d=AnnotationDialog(np.zeros((200,200,3),np.uint8),["person"],initial_task="pose")
  from annotation import Annotation
  d.annotations.append(Annotation([20,20,180,180]));d.canvas.selected_box=0;d.canvas.selection_changed.emit(0)
  d.point_tool_button.click();d.show();self.app.processEvents()
  original=d.source_points.copy()
  for pos in ((20,20),(22,22),(45,60)):
   QTest.mouseClick(d.canvas,Qt.MouseButton.LeftButton,pos=d.canvas._image_to_widget(*pos).toPoint())
  self.assertEqual(len(d.annotations[0].keypoints),3)
  np.testing.assert_array_equal(d.source_points,original)
  d.move_points_button.click()
  QTest.mouseClick(d.canvas,Qt.MouseButton.LeftButton,pos=d.canvas._image_to_widget(130,130).toPoint())
  self.assertEqual(len(d.annotations[0].keypoints),3)
  self.assertEqual(len(_closed_edges([(0,0),(1,1),(2,2)],closed=False)),2)
 def test_pose_points_and_perspective_survive_navigation_save_and_reload(self):
  with tempfile.TemporaryDirectory() as tmp, patch("main.keyboard.Listener") as listener, patch("main.QMessageBox.question",return_value=QMessageBox.StandardButton.Discard):
   root=Path(tmp);(root/"images").mkdir();(root/"labels").mkdir()
   files=[]
   for i in range(2):
    file=root/"images"/f"{i}.png";cv2.imwrite(str(file),np.zeros((200,200,3),np.uint8));files.append(str(file))
    (root/"labels"/f"{i}.txt").write_text("0 .5 .5 .8 .8 .2 .3 2\n")
   settings=deepcopy(DEFAULT_SETTINGS);settings["last_task"]="pose"
   c=AppController(self.app,root,settings);c.show_main()
   try:
    c._set_image_files(files,{f:root/"labels"/f"{i}.txt" for i,f in enumerate(files)})
    d=c.editor;d.canvas.selected_box=0;d.canvas.selection_changed.emit(0)
    d.source_controls[0][0].setValue(30)
    d.annotations[0].keypoints[0]=(65.,75.);d.annotations[0].pose_closed=False;d.canvas.changed.emit()
    self.assertTrue(d.edit_history.dirty)
    c.navigate_image(1);c.navigate_image(-1)
    self.assertEqual(d.annotations[0].keypoints[0],(65.,75.))
    d.canvas.selected_box=0;d.canvas.selection_changed.emit(0)
    self.assertEqual(float(d.source_points[0][0]),30.)
    d._request_save()
    self.assertFalse(d.edit_history.dirty)
    label=root/"labels/0.txt"
    details=load_pose_details(label,label.read_bytes(),1)
    self.assertEqual(details[0]["perspective_source"][0][0],30.)
    self.assertFalse(details[0]["pose_closed"])
    c.image_annotations.clear();c._display_image(0,c._read_image(files[0]))
    self.assertAlmostEqual(d.annotations[0].keypoints[0][0],65.)
    self.assertEqual(d.annotations[0].perspective_source[0][0],30.)
    self.assertFalse(d.annotations[0].pose_closed)
    self.assertEqual(load_pose_details(label,b"different",1),[])
   finally:
    c.quit()

if __name__=="__main__":unittest.main()
