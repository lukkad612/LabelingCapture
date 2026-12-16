"""Bidirectional planar maps. Templates store fractions of each image's pixel span."""
from __future__ import annotations

from copy import deepcopy
import cv2
import numpy as np

from geometry import validate_quad


MODES = {"rect": "四角拉正", "free": "自由四点", "fit": "多点透视", "mesh": "三角网格"}
CORNERS = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
MAX_PAIRS = 128


def perspective_preferences(value=None):
    value = value if isinstance(value, dict) else {}
    size = value.get("size")
    if not (isinstance(size, list) and len(size) == 2 and
            all(type(n) is int and 2 <= n <= 4096 for n in size)):
        size = None
    scope = value.get("scope")
    return dict(remember_scope=value.get("remember_scope") is not False,
                remember_size=value.get("remember_size") is not False,
                size=list(size) if size else None,
                scope=scope if scope in ("whole", "single", "batch") else "auto")


def default_plan(shape, box=None, source=None, target=None):
    h, w = shape[:2]
    if min(h, w) < 2:
        raise ValueError("校正需要至少 2 × 2 的图片。")
    x1, y1, x2, y2 = box if box is not None else (0, 0, w-1, h-1)
    span = np.array([w-1, h-1], dtype=float)
    start = np.clip([x1, y1], 0, span-1)
    end = np.clip([x2, y2], start+1, span)
    size = end-start+1
    dims = np.clip(np.rint(size * 1280 / max(size)), 2, 4096).astype(int)
    src = (start + (end-start) * np.array(CORNERS)) / span
    if source is not None:
        src = np.clip(np.asarray(source)/span, 0, 1)
    dst = np.asarray(target if target is not None else CORNERS, dtype=float)
    return dict(version=1, mode="rect" if np.allclose(dst, CORNERS) else "free",
                size=dims.tolist(), src=src.tolist(), dst=np.clip(dst, 0, 1).tolist(),
                enabled=[True]*4)


def validate_plan(data):
    if not isinstance(data, dict) or data.get("version") != 1 or data.get("mode") not in tuple(MODES):
        raise ValueError("无法识别透视模板。")
    size, enabled = data.get("size"), data.get("enabled")
    if (not isinstance(size, list) or len(size) != 2 or
            any(type(x) is not int or not 2 <= x <= 4096 for x in size)):
        raise ValueError("输出宽高应为 2–4096 像素。")
    if (not isinstance(enabled, list) or not 4 <= len(enabled) <= MAX_PAIRS
            or any(type(x) is not bool for x in enabled)):
        raise ValueError(f"需要 4–{MAX_PAIRS} 对控制点。")
    result = {k: deepcopy(data[k]) for k in ("version","mode","size","enabled")}
    for key in ("src", "dst"):
        try:
            pts = np.asarray(data.get(key), dtype=float)
        except (ValueError, TypeError, OverflowError):
            raise ValueError("控制点坐标格式无效。") from None
        if pts.shape != (len(enabled), 2) or not np.all((pts >= 0) & (pts <= 1)):
            raise ValueError("控制点应为成对的归一化坐标，范围 0–1。")
        result[key] = pts.tolist()
    return result


def points(plan, shape):
    quick = plan["mode"] in ("rect", "free")
    count = 4 if quick else len(plan["src"])
    src = np.array(plan["src"][:count]) * (np.array(shape[1::-1])-1)
    dst = CORNERS if plan["mode"] == "rect" else plan["dst"][:count]
    return src, np.array(dst) * (np.array(plan["size"])-1)


def _cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _mesh(src, dst):
    # Keep the same connectivity on both sides, including the inverse lookup.
    bounds = np.ceil(src.max(axis=0)).astype(int)+2
    sub = cv2.Subdiv2D((0, 0, int(bounds[0]), int(bounds[1])))
    for p in src:
        sub.insert(tuple(map(float, p)))
    faces = []
    used = set()
    for triangle in sub.getTriangleList():
        idx = [int(np.argmin(np.linalg.norm(src - p, axis=1))) for p in triangle.reshape(3,2)]
        if len(set(idx)) != 3:
            continue
        s,t = src[idx],dst[idx]
        if abs(_cross(*s)) < 1e-4 or abs(_cross(*t)) < 1e-4 or _cross(*s)*_cross(*t) <= 0:
            raise ValueError("网格翻折或退化，请调整对应点。")
        used.update(idx)
        faces.append(idx)
    if len(used) != len(src):
        raise ValueError("无法生成完整网格，请拉开重叠或共线的点。")
    # A consistent orientation alone does not prevent a self-intersecting boundary.
    border = set()
    for i,j,k in faces:
        for a,b in ((i,j),(j,k),(k,i)):
            border.symmetric_difference_update({tuple(sorted((a,b)))})
    for i,j in border:
        a,b = dst[i],dst[j]
        for k,l in border:
            if len({i,j,k,l}) != 4:
                continue
            c,d = dst[k],dst[l]
            if np.any(np.maximum(a,b) < np.minimum(c,d)) or np.any(np.maximum(c,d) < np.minimum(a,b)):
                continue
            if _cross(a,b,c)*_cross(a,b,d) <= 0 and _cross(c,d,a)*_cross(c,d,b) <= 0:
                raise ValueError("网格外边界相交，请调整目标点。")
    return faces


def _project(matrix, point):
    v = matrix @ (point[0], point[1], 1.)
    if abs(v[2]) < 1e-10 or not np.isfinite(v).all():
        return None
    return tuple(map(float, v[:2] / v[2]))


class PlaneMap:
    def __init__(self, plan, shape):
        data = validate_plan(plan)
        self.size = tuple(data["size"])
        self.mode = data["mode"]
        self.src, self.dst = points(data, shape)
        quick = self.mode in ("rect", "free")
        self.ids = np.arange(4) if quick else np.flatnonzero(data["enabled"])
        if len(self.ids) < 4:
            raise ValueError("请至少启用四对控制点。")
        src, dst = self.src[self.ids], self.dst[self.ids]
        for arr in (src,dst):
            if quick:
                validate_quad(arr)
            if any(np.any(np.linalg.norm(arr[:i] - p, axis=1)<1e-3) for i,p in enumerate(arr)):
                raise ValueError("控制点重合，请移动或禁用重复点。")
        self.inliers = set(self.ids)
        self.faces = []
        self.parts = []
        self.errors = {}
        self.matrix = None
        if self.mode == "mesh":
            for group in _mesh(src,dst):
                self.faces.append(self.ids[group])
                s,t = src[group].astype(np.float32),dst[group].astype(np.float32)
                self.parts.append((s,t,cv2.getAffineTransform(s,t),cv2.getAffineTransform(t,s)))
            return
        if quick:
            if _cross(*src[:3])*_cross(*dst[:3]) < 0:
                raise ValueError("两侧点序方向相反，请核对对应点。")
            matrix = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
        else:
            threshold = max(1., .003 * max(self.size))
            matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, threshold)
            if matrix is None or mask is None or mask.sum() < 4:
                raise ValueError("无法拟合，请检查对应关系，避免共线。")
            self.inliers = set(self.ids[mask.ravel().astype(bool)])
        if not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 1e12:
            raise ValueError("透视矩阵不稳定，请拉开控制点。")
        denom = self.src[list(self.inliers)] @ matrix[2,:2] + matrix[2,2]
        if denom.min() <= 0 <= denom.max():
            raise ValueError("控制点跨过透视消失线，请检查点对顺序。")
        self.matrix = matrix
        self.inverse = np.linalg.inv(matrix)
        for i in self.ids:
            mapped = self.map(self.src[i])
            self.errors[i] = float(np.linalg.norm(mapped-self.dst[i])) if mapped else float("inf")

    def map(self, point, reverse=False):
        if self.matrix is not None:
            return _project(self.inverse if reverse else self.matrix, point)
        for src,dst,forward,back in self.parts:
            if cv2.pointPolygonTest(dst if reverse else src, tuple(map(float,point)), True) >= -1e-4:
                return tuple(map(float, (back if reverse else forward) @ (*point,1.)))
        return None

    def warp(self, image, preview=False, *, mask=False):
        w,h = self.size
        # Display resolution is independent of exported pixel dimensions.
        if preview:
            factor = min(max(1., 1280/max(w,h)), 2048/max(w,h))
            w,h = max(2,round(w*factor)), max(2,round(h*factor))
        scale = np.array([w-1,h-1]) / (np.array(self.size)-1)
        bg = 0 if mask else (32,36,42)
        flags = cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR
        if self.matrix is not None:
            return cv2.warpPerspective(image, np.diag([*scale,1.]) @ self.matrix,
                                       (w,h), flags=flags, borderValue=bg)
        result = np.full((h,w) if mask else (h,w,3), bg, dtype=np.uint8)
        for src,dst,_,_ in self.parts:
            triangle = np.clip(dst*scale, 0, [w-1,h-1]).astype(np.float32)
            x,y,tw,th = cv2.boundingRect(triangle)
            local = triangle - np.float32([x,y])
            patch = cv2.warpAffine(image, cv2.getAffineTransform(src,local), (tw,th), flags=flags, borderValue=bg)
            region = np.zeros((th,tw), np.uint8)
            cv2.fillConvexPoly(region, np.rint(local).astype(np.int32), 255)
            cv2.copyTo(patch, region, result[y:y+th,x:x+tw])
        return result
