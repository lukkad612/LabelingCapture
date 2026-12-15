"""One viewport of the perspective editor. Coordinates always use the logical image."""
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget


from geometry import rotated_box_points


def marker_color(i):
    return QColor.fromHsv((45 + i*137) % 360, 152, 255)


class PlaneView(QWidget):
    def __init__(self, workspace, side):
        super().__init__()
        self.editor = workspace
        self.side = side
        self.setMinimumSize(210, 164)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.image = QImage()
        self.zoom = 1.
        self.pan = QPointF()
        self.pan_from = None
        self.drag = False
        self.drag_position = None
        self.hover = self.cross = None
        self.setAccessibleName("校正图" if side else "原图")

    @property
    def span(self):
        return self.editor.spans[self.side]

    def set_pixels(self, image):
        h,w = image.shape[:2]
        self.image = QImage(image.data, w,h, image.strides[0], QImage.Format.Format_RGB888).copy()
        self.update()

    def bounds(self):
        w,h = self.span+1
        scale = min((self.width()-44)/w, (self.height()-44)/h)*self.zoom
        x = (self.width()-w*scale)/2 + self.pan.x()
        y = (self.height()-h*scale)/2 + self.pan.y()
        return QRectF(x,y,w*scale,h*scale)

    def screen_point(self, point):
        r = self.bounds()
        return QPointF(r.left()+r.width()*point[0]/self.span[0],
                       r.top()+r.height()*point[1]/self.span[1])

    def pixel(self, pos):
        r = self.bounds()
        uv = ((pos.x()-r.left())/r.width(), (pos.y()-r.top())/r.height())
        return tuple(map(float, np.clip(uv,0,1)*self.span))

    def fit(self):
        self.zoom = 1.
        self.pan = QPointF()
        self._view_changed()

    def _view_changed(self):
        r = self.bounds()
        mx = max(0.,(r.width()+self.width())*.5-50)
        my = max(0.,(r.height()+self.height())*.5-50)
        self.pan = QPointF(max(-mx,min(self.pan.x(),mx)),max(-my,min(self.pan.y(),my)))
        self.editor.zooms[self.side].setText(f"{self.zoom:.0%}")
        if self.hover is not None:
            self.editor.aim(self.side,self.pixel(self.hover))
        self.update()

    def wheelEvent(self, event):
        self.hover = event.position()
        anchor = self.pixel(self.hover)
        before = self.screen_point(anchor)
        self.zoom = min(20.,max(.25,self.zoom*1.15**(event.angleDelta().y()/120)))
        self.pan += before-self.screen_point(anchor)
        self._view_changed()
        event.accept()

    def mouseDoubleClickEvent(self,event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self.pan_from = None
            self.fit()
        else:
            super().mouseDoubleClickEvent(event)

    def candidates(self):
        d = self.editor
        if d.tool == "pose":
            return d.pose_points(self.side)
        return d.pairs[self.side]

    def hit(self, pos):
        distances = [((self.screen_point(p)-pos).manhattanLength(),i)
                     for i,p in enumerate(self.candidates()) if p is not None]
        distance, i = min(distances,default=(100,-1))
        return i if distance <= 16 else -1

    def mousePressEvent(self, event):
        self.setFocus()
        pos = event.position()
        self.hover = pos
        d = self.editor
        if event.button() == Qt.MouseButton.MiddleButton:
            self.pan_from = pos-self.pan
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() == Qt.MouseButton.RightButton:
            d.set_tool("adjust")
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        point = self.pixel(pos)
        if d.tool == "pair":
            if self.bounds().contains(pos):
                d.pair_click(self.side,point)
            return
        index = self.hit(pos)
        if index >= 0:
            d.select(index)
            self.drag = d.can_move(self.side)
            if self.drag:
                self.drag_position = pos
                d.begin_change()
        elif d.tool == "pose" and self.bounds().contains(pos):
            d.add_key(self.side,point)
        d.aim(self.side,point)

    def mouseMoveEvent(self,event):
        self.hover = event.position()
        if self.pan_from is not None:
            self.pan = self.hover-self.pan_from
            self._view_changed()
            return
        point = self.pixel(self.hover)
        if self.drag:
            self.drag_position = self.hover
            self.editor.move_selected(self.side,point)
        self.editor.aim(self.side,point)

    def mouseReleaseEvent(self,event):
        if event.button()==Qt.MouseButton.MiddleButton:
            self.pan_from = None
            self.setCursor(Qt.CursorShape.CrossCursor)
        if event.button()==Qt.MouseButton.LeftButton and self.drag:
            self.drag = False
            # A fast drag can finish between two mouse-move events. A click
            # alone must not snap a subpixel control point to the cursor.
            if self.drag_position.toPoint() != event.position().toPoint():
                point = self.pixel(event.position())
                self.editor.move_selected(self.side, point)
                self.editor.aim(self.side, point)
            self.drag_position = None
            self.editor.finish_change()

    def leaveEvent(self,event):
        self.hover = None
        self.editor.aim(self.side,None)
        super().leaveEvent(event)

    def keyPressEvent(self, event):
        steps = {Qt.Key.Key_Left:(-1,0), Qt.Key.Key_Right:(1,0),
                 Qt.Key.Key_Up:(0,-1), Qt.Key.Key_Down:(0,1)}
        if event.key() in steps:
            delta = np.array(steps[event.key()]) * (10 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1)
            self.editor.nudge(self.side,delta)
        elif event.key() == Qt.Key.Key_Delete:
            self.editor.remove()
        else:
            super().keyPressEvent(event)

    def _path(self,painter,pts,color,closed=True,dash=False):
        pen = QPen(color,1.4,Qt.PenStyle.DashLine if dash else Qt.PenStyle.SolidLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        poly = QPolygonF([self.screen_point(p) for p in pts])
        if closed and len(poly)>2:
            painter.drawPolygon(poly)
        elif len(poly)>1:
            painter.drawPolyline(poly)

    def _marker(self,painter,p,label,color,selected,small=False):
        if p is None or not self.editor.inside(self.side,p):
            return
        center = self.screen_point(p)
        radius = 4 if small else 6
        painter.setPen(QPen(QColor("#141e2b"),1.5))
        painter.setBrush(color)
        painter.drawEllipse(center,radius,radius)
        if selected:
            painter.setPen(QPen(QColor("#ffffff"),2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center,radius+3,radius+3)
        if not small or selected:
            box = QRectF(center.x()+8,center.y()-21,painter.fontMetrics().horizontalAdvance(label)+8,18)
            if box.right()>self.width():
                box.moveRight(center.x()-8)
            if box.top()<0:
                box.moveTop(center.y()+6)
            painter.fillRect(box,QColor(16,26,40,205))
            painter.setPen(color)
            painter.drawText(box,Qt.AlignmentFlag.AlignCenter,label)

    def paintEvent(self,event):
        d = self.editor
        painter = QPainter(self)
        painter.fillRect(self.rect(),QColor("#20242a"))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.bounds()
        if not self.image.isNull():
            painter.drawImage(r,self.image)
        if d.grid.isChecked():
            painter.save()
            painter.setClipRect(r)
            for axis in (0,1):
                for k in range(1,4):
                    a = np.zeros(2)
                    a[axis] = d.spans[1][axis]*k/4
                    b = a.copy()
                    b[1-axis] = d.spans[1][1-axis]
                    if not self.side:
                        if not d.model or d.model.mode=="mesh":
                            continue
                        a,b = d.model.map(a,True),d.model.map(b,True)
                        if a is None or b is None:
                            continue
                    self._path(painter,[a,b],QColor(247,251,255,145),False,True)
            painter.restore()
        if self.side and d.model and d.show_boxes.isChecked():
            painter.save()
            painter.setClipRect(r)
            for i, region in d.boxes:
                active = d.pose_index in (-1, i)
                color = QColor("#59ffaf" if active else "#ffbb62")
                corners = rotated_box_points(region["box"], region.get("angle", 0))
                self._path(painter, corners, color, dash=not active)
                if "polygon" in region:
                    self._path(painter, region["polygon"], color)
                label = d.target.itemText(i)
                w = painter.fontMetrics().horizontalAdvance(label)+10
                anchor = self.screen_point(np.min(corners, axis=0))
                rect = QRectF(max(r.left(), min(anchor.x()+3, r.right()-w)),
                              max(r.top(), min(anchor.y()+4, r.bottom()-20)), w, 19)
                painter.fillRect(rect, QColor(9,26,36,215))
                painter.setPen(color)
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
            painter.restore()
        pairs = d.pairs[self.side]
        controls = d.tool != "pose"
        if controls:
            if d.model and d.model.faces:
                for face in d.model.faces:
                    self._path(painter,pairs[face],QColor(255,211,90,175))
            elif len(pairs)==4 or d.plan["mode"] in ("rect","free"):
                self._path(painter,pairs[:4],QColor("#ffd170"),True,True)
            for i,p in enumerate(pairs):
                enabled = d.quick or d.plan["enabled"][i]
                color = marker_color(i) if enabled else QColor("#929ba8")
                if enabled and d.model and i not in d.model.inliers:
                    color = QColor("#ff7373")
                self._marker(painter,p,("T" if self.side else "S")+str(i+1),color,d.selected==i)
            if d.pending is not None and not self.side:
                self._marker(painter,d.pending,"待配对",QColor("#fff8b8"),True)
        if d.pose is not None:
            keys = d.pose_points(self.side)
            blue = QColor("#64d5ff")
            ordered = [p for p,original in zip(keys,d.pose.keypoints) if original is not None]
            if d.pose.pose_closed and len(ordered)>2:
                ordered.append(ordered[0])
            for first,second in zip(ordered,ordered[1:]):
                if d.inside(self.side,first) and d.inside(self.side,second):
                    self._path(painter,[first,second],blue,False)
            for i,p in enumerate(keys):
                self._marker(painter,p,f"P{i+1}",blue,not controls and d.selected==i,controls)
        if self.cross is not None:
            center = self.screen_point(self.cross)
            painter.setPen(QPen(d.crosshair_color,1))
            painter.drawLine(QPointF(r.left(),center.y()),QPointF(r.right(),center.y()))
            painter.drawLine(QPointF(center.x(),r.top()),QPointF(center.x(),r.bottom()))
            if self.hover is not None and d.loupe.isChecked() and not self.image.isNull():
                self._magnify(painter,center)
        painter.end()

    def _magnify(self,painter,center):
        # Nearest-neighbor detail, including padded borders when hovering at a corner.
        edge = min(132,self.height()*.44,self.width()*.40)
        x = 10 if center.x()>self.width()/2 else self.width()-edge-10
        square = QRectF(x,10,edge,edge)
        painter.save()
        painter.setClipRect(square)
        painter.fillRect(square,QColor("#111824"))
        painter.translate(square.center())
        factor = max(3.,3.*self.image.width()/self.bounds().width())
        painter.scale(factor,factor)
        painter.translate(-center)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform,False)
        painter.drawImage(self.bounds(),self.image)
        painter.restore()
        painter.setPen(QPen(QColor("#f6cd5c"),1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(square)
        for dx,dy in ((edge/2,0),(0,edge/2)):
            off = QPointF(dx,dy)
            painter.drawLine(square.center()-off,square.center()+off)
