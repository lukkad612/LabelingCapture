"""Shared defaults for settings, canvas and dialogs."""

SHORTCUTS = {
    "save": ("保存标注", "Ctrl+S"),
    "toggle_task": ("切换标注模式", "Ctrl+T"),
    "prelabel": ("模型预标注", "Ctrl+P"),
    "cancel": ("取消 / 关闭标注", "Esc"),
    "previous_image": ("上一张图片", "A"),
    "next_image": ("下一张图片", "D"),
    "magic_wand": ("分割魔棒", "M"),
    "brush": ("分割画笔", "B"),
    "eraser": ("分割橡皮", "E"),
    "undo": ("撤销", "Ctrl+Z"),
    "redo": ("重做", "Ctrl+Y"),
    "delete": ("删除选中框", "Delete"),
    "confirm_box": ("确认正在绘制的框", "Return"),
    "clear_point": ("清除选中关键点", "Backspace"),
    "camera_capture": ("摄像机截帧", "Space"),
}
for name, label, key in (("left", "左", "Left"), ("right", "右", "Right"),
                         ("up", "上", "Up"), ("down", "下", "Down")):
    SHORTCUTS[f"move_{name}"] = (f"向{label}微调 1 像素", key)
    SHORTCUTS[f"move_{name}_fast"] = (f"向{label}微调 10 像素", f"Shift+{key}")
for index in range(1, 10):
    SHORTCUTS[f"class_{index}"] = (f"切换至第 {index} 个类别", str(index))

PLANE_SHORTCUTS = {
    "plane_previous": ("上一目标", "A"),
    "plane_next": ("下一目标", "D"),
    "plane_whole": ("整图校正", "Ctrl+1"),
    "plane_single": ("单目标校正", "Ctrl+2"),
    "plane_batch": ("多目标独立校正", "Ctrl+3"),
    "plane_boxes": ("显示或隐藏全部目标框", "H"),
    "plane_copy": ("控制点转关键点", "Ctrl+K"),
    "plane_export": ("导出校正图和标签", "Ctrl+Shift+S"),
    "plane_apply": ("应用并返回", "Ctrl+Return"),
}
SHORTCUTS.update(PLANE_SHORTCUTS)
DEFAULT_SHORTCUTS = {name: value[1] for name, value in SHORTCUTS.items()}


def validate_shortcuts(values):
    from PySide6.QtGui import QKeySequence
    reserved = ("Esc", "Delete", "Ctrl+Z", "Ctrl+Y", "Return", "Enter", "Tab",
                "Up", "Down", "Left", "Right", "Shift+Up", "Shift+Down", "Shift+Left", "Shift+Right")
    seen = {(True, QKeySequence(key).toString(QKeySequence.SequenceFormat.PortableText)):
            "校正窗口内置操作" for key in reserved}
    result = {}
    for name, (_, default) in SHORTCUTS.items():
        value = values.get(name, default)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"快捷键“{SHORTCUTS[name][0]}”不能为空")
        parsed = QKeySequence.fromString(value.strip(), QKeySequence.SequenceFormat.PortableText)
        canonical = parsed.toString(QKeySequence.SequenceFormat.PortableText)
        if not canonical.strip():
            raise ValueError(f"快捷键“{SHORTCUTS[name][0]}”无效：{value}")
        key = (name in PLANE_SHORTCUTS, canonical)
        if key in seen:
            raise ValueError(f"快捷键重复：{canonical}（{seen[key]}、{SHORTCUTS[name][0]}）")
        seen[key] = SHORTCUTS[name][0]
        result[name] = value.strip()
    return result
