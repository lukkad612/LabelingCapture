"""Compact, keyboard-accessible toolbar controls for the annotation workspace."""
from functools import lru_cache

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLayout, QToolButton


# Single-stroke icons render on high-DPI screens without extra font dependencies.
_PATHS = {
    "perspective": "M3 19L7 5H17L21 19ZM12 5V19M5 11H19",
    "folder": "M2 7V5Q2 4 4 4H9L11 7H20Q22 7 22 9V18Q22 20 20 20H4Q2 20 2 18ZM2 10H22",
    "image": "M5 3H19Q21 3 21 5V19Q21 21 19 21H5Q3 21 3 19V5Q3 3 5 3ZM3 17L9 11L14 16L17 13L21 17M17 8A1.5 1.5 0 1 1 14 8A1.5 1.5 0 1 1 17 8",
    "video": "M4 4H20V20H4ZM4 8H20M8 4L11 8M14 4L17 8M10 12L14 14L10 16Z",
    "tag": "M3 3H12L22 13L13 22L3 12ZM9 8A1 1 0 1 1 7 8A1 1 0 1 1 9 8",
    "camera": "M4 6H15Q16 6 16 8V16Q16 18 15 18H4Q2 18 2 16V8Q2 6 4 6ZM16 10L22 7V17L16 14",
    "capture": "M3 9V4H8M16 4H21V9M21 15V20H16M8 20H3V15M16 12A4 4 0 1 1 8 12A4 4 0 1 1 16 12",
    "model": "M12 2L21 7V17L12 22L3 17V7ZM3 7L12 12L21 7M12 12V22",
    "train": "M3 3V20H22M7 15L11 10L15 13L21 5M16 5H21V10",
    "config": "M5 2H14L20 8V22H5ZM14 2V8H20M9 13H16M9 17H14",
    "settings": "M3 6H7M11 6H21M3 12H13M17 12H21M3 18H7M11 18H21M11 6A2 2 0 1 1 7 6A2 2 0 1 1 11 6M17 12A2 2 0 1 1 13 12A2 2 0 1 1 17 12M11 18A2 2 0 1 1 7 18A2 2 0 1 1 11 18",
    "help": "M22 12A10 10 0 1 1 2 12A10 10 0 1 1 22 12M9 9C9 5 16 5 15 10C14.5 12 12 12 12 14M12 17V17.3",
    "box": "M3 3H7V7H3ZM17 3H21V7H17ZM3 17H7V21H3ZM17 17H21V21H17ZM7 5H17M7 19H17M5 7V17M19 7V17",
    "points": "M8 16L11 8M14 8L17 16M8 18A2 2 0 1 1 4 18A2 2 0 1 1 8 18M14 6A2 2 0 1 1 10 6A2 2 0 1 1 14 6M20 18A2 2 0 1 1 16 18A2 2 0 1 1 20 18",
    "auto": "M2 14Q9 13 10 5Q11 13 18 14Q11 15 10 22Q9 15 2 14ZM18 2V9M14.5 5.5H21.5",
    "delete": "M3 6H21M9 6V3H15V6M6 6L7 21H17L18 6M10 10V17M14 10V17",
    "undo": "M4 10L10 4M4 10L10 16M4 10H14Q21 10 21 19",
    "redo": "M20 10L14 4M20 10L14 16M20 10H10Q3 10 3 19",
    "save": "M3 3H17L21 7V21H3ZM8 3V9H16V3M7 21V14H17V21",
    "all": "M3 15V3H15M7 7H18L21 10V21H7ZM11 7V12H17V7M11 21V16H17V21",
    "close": "M6 6L18 18M6 18L18 6",
    "add": "M5 12H19M12 5V19",
    "minus": "M5 12H19",
    "previous": "M15 5L8 12L15 19",
    "next": "M9 5L16 12L9 19",
}


@lru_cache(maxsize=64)
def icon(name, color="#415570"):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
           f'<path d="{_PATHS[name]}" fill="none" stroke="{color}" stroke-width="1.8" '
           'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    pixmap = QPixmap(48, 48)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    return QIcon(pixmap)


_STYLE = """
QFrame#toolStrip {background: #ffffff; border-bottom: 1px solid #dce3ed;}
QFrame#toolStrip QLabel {color: #53647b;}
QFrame#toolStrip QToolButton {
    border: 1px solid transparent; border-radius: 5px; background: transparent;
    padding: 4px 6px; color: #25364e;
}
QFrame#toolStrip QToolButton:hover {background: #eef3fa;}
QFrame#toolStrip QToolButton:pressed, QFrame#toolStrip QToolButton:checked {
    background: #e6f0ff; color: #175cc4; border-color: #cbdef9;
}
QFrame#toolStrip QToolButton[accent="true"] {background: #2463c9; color: white;}
QFrame#toolStrip QToolButton[accent="true"]:hover {background: #184fae;}
QFrame#toolStrip QToolButton:disabled {color: #9aaabe; background: transparent; border-color: transparent;}
QFrame#toolStrip QToolButton:focus {border-color: #6a9fe9;}
QFrame#toolStrip QComboBox {padding: 4px 8px; border-color: #cdd7e5; border-radius: 5px;}
QMenu {background: white; color: #25364e; border: 1px solid #ccd7e6; padding: 4px;}
QMenu::item {padding: 7px 22px 7px 14px;}
QMenu::item:selected {background: #e6f0ff; color: #175cc4;}
QMenu::item:disabled {color: #9aaabe;}
"""


class ToolStrip(QFrame):
    """Collapse low-priority text first. Actions and keyboard hints stay available."""

    def __init__(self):
        super().__init__()
        self.setObjectName("toolStrip")
        self.setStyleSheet(_STYLE)
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(8, 5, 8, 5)
        self.row.setSpacing(3)
        self.row.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        self.buttons = []
        self.setMinimumWidth(670)

    def separator(self):
        line = QFrame()
        line.setFixedSize(1, 18)
        line.setStyleSheet("background: #d9e1ec;")
        self.row.addSpacing(4)
        self.row.addWidget(line)
        self.row.addSpacing(4)

    def button(self, name, title, callback=None, *, priority=1, accent=False):
        button = QToolButton(self)
        button.setText(title)
        button.setAccessibleName(title)
        button.setToolTip(title)
        button.setProperty("accent", accent)
        button.setIconSize(QSize(17, 17))
        button.setIcon(icon(name, "#ffffff" if accent else "#415570"))
        if callback:
            button.clicked.connect(callback)
        self.buttons.append((priority, button))
        self.row.addWidget(button)
        return button

    def fit(self):
        # Measure actual font and menu widths once the controls have been styled.
        for _, button in self.buttons:
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.row.invalidate()
        minimum = self.row.minimumSize().width() + 6
        self.setMinimumWidth(max(670, minimum))
        remaining = self.width() - minimum
        for priority, button in sorted(self.buttons, key=lambda pair: -pair[0]):
            if not priority or button.isHidden():
                continue
            narrow = button.sizeHint().width()
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            extra = button.sizeHint().width() - narrow
            if extra > remaining:
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            else:
                remaining -= extra
        self.row.activate()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()

    def showEvent(self, event):
        super().showEvent(event)
        self.fit()
