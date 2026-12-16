import os, unittest
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QPixmap
from PySide6.QtWidgets import QApplication
from annotation import Annotation, AnnotationCanvas, AnnotationDialog, _PerspectivePreview

class ConnectionPreviewTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.app=QApplication.instance() or QApplication([])
 def tearDown(self):
  for w in QApplication.topLevelWidgets():
   w.hide();w.deleteLater()
  QApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)
 def canvas(self):
  source=np.float32([[30,30],[170,50],[140,170],[40,150]])
  c=AnnotationCanvas(np.zeros((200,200,3),np.uint8),
      [Annotation([10,10,190,190],keypoints=[(50.,50.),(100.,60.)])],source)
  c.task="pose";c.selected_box=0;c.resize(400,400);c.show();self.app.processEvents()
  return c
 def colored_near(self,image,point,color):
  for x in range(round(point.x())-4,round(point.x())+5):
   for y in range(round(point.y())-4,round(point.y())+5):
    pixel=image.pixelColor(x,y)
    if color=="blue" and pixel.blue()>170 and pixel.green()>120 and pixel.red()<120:return True
    if color=="gold" and pixel.red()>170 and pixel.green()>140 and pixel.blue()<140:return True
  return False
 def move(self,c,point):
  p=c._image_to_widget(*point)
  c.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove,p,p,Qt.MouseButton.NoButton,Qt.MouseButton.NoButton,Qt.KeyboardModifier.NoModifier))
 def test_mouse_preview_renders_next_edge_without_adding_points(self):
  c=self.canvas();c.set_tool("point_add");before=list(c.annotations[0].keypoints)
  self.move(c,(150,130))
  self.assertTrue(self.colored_near(c.grab().toImage(),c._image_to_widget(125,95),"blue"))
  self.assertEqual(c.annotations[0].keypoints,before)
  c.set_tool("point_move");self.move(c,(150,130))
  self.assertFalse(self.colored_near(c.grab().toImage(),c._image_to_widget(125,95),"blue"))
 def test_closed_hover_preview_respects_toggle(self):
  c=self.canvas();c.set_tool("point_add");self.move(c,(150,130))
  self.assertTrue(self.colored_near(c.grab().toImage(),c._image_to_widget(100,90),"blue"))
  c.annotations[0].pose_closed=False;c.update()
  self.assertFalse(self.colored_near(c.grab().toImage(),c._image_to_widget(100,90),"blue"))
 def test_source_quad_closure_tracks_dragged_corner(self):
  c=self.canvas()
  self.assertTrue(self.colored_near(c.grab().toImage(),c._image_to_widget(35,90),"gold"))
  c.source_points[0]=(80,40);c.update()
  self.assertTrue(self.colored_near(c.grab().toImage(),c._image_to_widget(60,95),"gold"))
 def test_target_outline_and_invalid_drag_still_preview(self):
  d=AnnotationDialog(np.zeros((200,200,3),np.uint8),["object"],initial_task="pose")
  d.annotations.append(Annotation([20,20,180,180]));d.canvas.selected_box=0;d.canvas.selection_changed.emit(0)
  self.assertFalse(d._preview_pixmap.isNull())
  d.preview._drag_index=0
  d.target_controls[0][0].setValue(d.target_controls[1][0].value())
  self.assertFalse(d.preview.pixmap().isNull())
  self.assertEqual(d.preview._target_points[0][0],d.target_points[0][0])
  p=_PerspectivePreview();p.resize(400,400)
  pixmap=QPixmap(400,400);pixmap.fill(Qt.GlobalColor.black);p.setPixmap(pixmap)
  p.set_target_geometry(np.float32([[20,20],[180,30],[160,180],[30,170]]),200,200)
  p.show();self.app.processEvents()
  point=p._point_position(np.float32([25,95]),p._pixmap_rect())
  self.assertTrue(self.colored_near(p.grab().toImage(),point,"gold"))

if __name__=="__main__":unittest.main()
