"""Shared rules for YOLO point layouts. A shape is (point count, dimensions)."""
import json
import math
import re
from pathlib import Path


def yaml_shape(root: Path):
    """Read a simple kpt_shape declaration without importing the model runtime."""
    for filename in ("data.yaml", "data.yml"):
        try:
            text = (root / filename).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            continue
        match = re.search(r"(?m)^kpt_shape:\s*(?:\[\s*(\d+)\s*,\s*([23])\s*\]|-\s*(\d+)\s*\n\s*-\s*([23]))\s*(?:#.*)?$", text)
        if match:
            fields = [int(v) for v in match.groups() if v]
            if fields[0]:
                return tuple(fields)
    return None


def sidecar_shape(label: Path, content: bytes):
    import hashlib
    try:
        data = json.loads(label.with_suffix(".pose.json").read_text(encoding="utf-8-sig"))
        if data.get("label_sha256") == hashlib.sha256(content).hexdigest():
            k, d = data.get("kpt_shape", (0, 0))
            if type(k) is int and k > 0 and d in (2, 3):
                return k, int(d)
    except (AttributeError, OSError, ValueError, TypeError):
        pass
    return None


def pose_options(values):
    """All legal layouts for one row excluding the class ID."""
    rest = values[4:]
    if not rest or not all(math.isfinite(v) and 0 <= v <= 1 for v in values[:4]):
        return set()
    if min(values[2:4]) <= 0:
        return set()
    result = set()
    for d in (2, 3):
        if len(rest) % d == 0 and all(
            (v in (0, 1, 2)) if d == 3 and i % d == 2 else (0 <= v <= 1)
            for i, v in enumerate(rest)
        ):
            result.add((len(rest)//d, d))
    return result


def resolve_pose(options, hint=None):
    if len(options) == 1:
        return next(iter(options))
    if hint and hint in options:
        return hint
    if not options:
        raise ValueError("关键点数量不一致或格式不符。请统一点数及 XY / XYV 格式。")
    raise ValueError("这些列同时符合 XY 和 XYV。请明确选择格式，或在 data.yaml 中指定 kpt_shape。")


def validate_pose(annotations, dimensions, count=0):
    if dimensions not in (2, 3):
        raise ValueError("请选择 XY 或 XYV 关键点格式。")
    for i, item in enumerate(annotations, 1):
        keys = item.get("keypoints", [])
        if not keys:
            raise ValueError(f"目标 {i} 没有训练关键点。请先加点或在「透视校正」中点「控制点转关键点」。仅画框请使用 detect。")
        if not count:
            count = len(keys)
        if len(keys) != count:
            raise ValueError(f"目标 {i} 关键点数量不一致，应为 {count} 个，当前 {len(keys)} 个。")
        visibility = item.get("keypoint_visibility", [])
        for j, point in enumerate(keys):
            if dimensions == 2 and (point is None or (j < len(visibility) and visibility[j] == 1)):
                raise ValueError(f"目标 {i} 的 P{j+1} 缺失或被遮挡。请补点或选择保留可见度的 XYV。")
            if point is not None and (len(point) != 2 or not all(math.isfinite(v) for v in point)):
                raise ValueError(f"目标 {i} 的 P{j+1} 坐标无效。")
    return count
