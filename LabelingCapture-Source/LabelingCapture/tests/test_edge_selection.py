import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from annotation import Annotation, AnnotationCanvas, AnnotationDialog


class EdgeSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        # At 50% zoom the image spans (100, 100) to (300, 200).
        self.image = np.zeros((100, 200, 3), np.uint8)
        self.canvas = AnnotationCanvas(self.image, [], np.zeros((4, 2), np.float32))
        self.canvas.resize(400, 300)
        self.canvas._zoom = .5
        self.canvas.show()
        self.app.processEvents()
        self.points = []
        self.canvas.pointer_position_changed.connect(self.points.append)

    def tearDown(self):
        self.canvas.hide()
        self.canvas.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def move(self, x, y, canvas=None):
        canvas = canvas or self.canvas
        p = QPointF(x, y)
        QApplication.sendEvent(canvas, QMouseEvent(
            QEvent.Type.MouseMove, p, p, Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))

    def click(self, x, y, button=Qt.MouseButton.LeftButton):
        QTest.mouseClick(self.canvas, button, pos=QPoint(x, y))

    def test_crosshair_draws_on_four_sides_and_corners_only_inside_image(self):
        for raw, expected in [
            ((10, 130), (0, 30)), ((390, 155), (200, 55)),
            ((160, 70), (60, 0)), ((180, 240), (80, 100)),
            ((0, 0), (0, 0)), ((350, 55), (200, 0)),
            ((85, 250), (0, 100)), ((360, 240), (200, 100)),
        ]:
            with self.subTest(raw=raw):
                self.move(*raw)
                self.assertEqual(self.points[-1], expected)
                frame = self.canvas.grab().toImage()
                dpr = frame.devicePixelRatio()
                # The cosmetic guide occupies one physical pixel even at 200% DPI.
                def bright(x, y):
                    return frame.pixelColor(x, y).red() > 80
                x = round((100 + expected[0]) * dpr)
                y = round((100 + expected[1]) * dpr)
                self.assertTrue(any(bright(x+i, round(175*dpr)) for i in (-1, 0, 1)))
                self.assertTrue(any(bright(round(220*dpr), y+i) for i in (-1, 0, 1)))
                for i in (-1, 0, 1):
                    self.assertFalse(bright(round(70*dpr), y+i))
                    self.assertFalse(bright(x+i, round(240*dpr)))

    def test_margin_to_opposite_corner_and_undo(self):
        d = AnnotationDialog(self.image, ["box"])
        self.addCleanup(d.deleteLater)
        d.resize(1100, 740)
        d.show()
        self.app.processEvents()
        c = d.canvas
        c._zoom = .5
        QTest.mouseClick(c, Qt.MouseButton.LeftButton, pos=QPoint(5, 5))
        QTest.mouseClick(c, Qt.MouseButton.LeftButton, pos=QPoint(c.width()-5, c.height()-5))
        self.assertEqual(c.annotations[0].box, [0, 0, 200, 100])
        d.undo()
        self.assertEqual(c.annotations, [])
        d.redo()
        self.assertEqual(c.annotations[0].box, [0, 0, 200, 100])
        d.hide()

    def test_second_click_in_margin_uses_click_without_prior_move(self):
        self.click(200, 140)
        self.click(12, 185)
        self.assertEqual(self.canvas.annotations[0].box, [0, 40, 100, 85])
        self.assertIsNone(self.canvas._draft_box)

    def test_right_click_or_enter_commit_shown_preview(self):
        for confirm in ("right", "enter"):
            self.canvas.annotations.clear()
            self.click(160, 145)
            self.move(340, 280)
            self.assertEqual(self.canvas._draft_box, [60, 45, 200, 100])
            if confirm == "right":
                self.click(340, 280, Qt.MouseButton.RightButton)
            else:
                QApplication.sendEvent(self.canvas, QEvent(QEvent.Type.Leave))
                self.assertIsNone(self.points[-1])
                QTest.keyClick(self.canvas, Qt.Key.Key_Return)
            self.assertEqual(self.canvas.annotations[0].box, [60, 45, 200, 100])

    def test_zoom_pan_and_resize_refresh_preview(self):
        self.click(180, 140)
        self.move(50, 180)
        self.canvas._zoom_at(QPointF(200, 150), 120)
        self.assertEqual(self.canvas._draft_box[2], 0)
        self.assertAlmostEqual(self.canvas._draft_box[3], 50 + 30/1.15)
        QTest.mousePress(self.canvas, Qt.MouseButton.MiddleButton, pos=QPoint(50, 180))
        self.move(60, 170)
        QTest.mouseRelease(self.canvas, Qt.MouseButton.MiddleButton, pos=QPoint(60, 170))
        self.assertEqual(tuple(self.canvas._draft_box[2:]), self.points[-1])
        self.canvas.resize(440, 320)
        self.app.processEvents()
        self.move(30, 175)
        point = self.canvas._widget_to_image_clamped(QPointF(30, 175))
        self.assertEqual(tuple(self.canvas._draft_box[2:]), point)
        self.click(30, 175)
        self.assertEqual(self.canvas.annotations[0].box, [0, 40, 80, point[1]])

    def test_edge_start_ignores_box_against_edge_but_keeps_rotated_handle(self):
        c = self.canvas
        c.annotations.append(Annotation([0, 20, 65, 80]))
        c.selected_box = 0
        self.click(12, 150)
        self.assertEqual(c._draft_box[:2], [0, 50])
        self.click(210, 190)
        self.assertEqual(c.annotations[0].box, [0, 20, 65, 80])
        self.assertEqual(c.annotations[1].box, [0, 50, 110, 90])
        c.annotations[0].angle = 45
        c.selected_box = 0
        p = next(p for p in c._corner_handles(c.annotations[0]) if p.x() < 100)
        QTest.mousePress(c, Qt.MouseButton.LeftButton, pos=p.toPoint())
        self.assertEqual(c._drag_kind, "resize_rotated")
        QTest.mouseRelease(c, Qt.MouseButton.LeftButton, pos=p.toPoint())

    def test_non_box_tools_do_not_label_margin_and_zero_area_is_rejected(self):
        self.click(20, 110)
        self.click(20, 160)
        self.assertFalse(self.canvas.annotations)
        for task, tool in (("segment", "brush"), ("segment", "magic"), ("pose", "point_add")):
            self.canvas.set_task(task)
            self.canvas.set_tool(tool)
            self.click(330, 150)
            self.assertFalse(self.canvas.annotations)
            self.assertIsNone(self.canvas._draft_box)

    def test_magnifier_follows_bottom_right_without_out_of_bounds_lookup(self):
        d = AnnotationDialog(self.image, ["box"])
        self.addCleanup(d.deleteLater)
        d.resize(1100, 740)
        d.show()
        self.app.processEvents()
        c = d.canvas
        c._zoom = .5
        self.move(c.width()-1, c.height()-1, c)
        self.assertEqual(d.preview_magnifier._center, (199, 99))
        d.hide()
