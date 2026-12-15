"""Export new training samples in the rectified image's coordinate system."""
from pathlib import Path

import cv2
import numpy as np

from geometry import rotated_box_points
from label_schema import validate_pose
from storage import save_sample


def _region(model, shape, item, task):
    # Using the same inverse sampler as the image also clips against the
    # actual mesh boundary. Projecting just the four corners misses bent edges.
    mask = np.zeros(shape[:2], np.uint8)
    if task in ("segment", "obb"):
        poly = (item.polygon if task == "segment"
                else rotated_box_points(item.box, item.angle))
        if len(poly) < 3:
            raise ValueError("分割轮廓至少需要三个点。")
        cv2.fillPoly(mask, [np.rint(poly).astype(np.int32)], 255)
    else:
        left, top, right, bottom = np.rint(item.box).astype(int)
        mask[max(0,top):max(0,bottom), max(0,left):max(0,right)] = 255
    return model.warp(mask, mask=True)


def _outside_rect(model, item, task):
    # Rectification samples only the source quadrilateral. Skip distant masks
    # before allocating image-sized arrays, especially during batch checks.
    if model.mode != "rect":
        return False
    if task == "obb":
        points = rotated_box_points(item.box, item.angle)
    elif task == "segment" and len(item.polygon) >= 3:
        points = np.asarray(item.polygon)
    else:
        points = np.reshape(item.box, (2, 2))
    return bool(np.any(points.max(axis=0)+1 < model.src.min(axis=0)) or
                np.any(points.min(axis=0)-1 > model.src.max(axis=0)))


def region_visible(model, shape, item, task):
    return not _outside_rect(model, item, task) and bool(cv2.countNonZero(_region(model, shape, item, task)))


def projected_region(model, shape, item, task, index):
    if _outside_rect(model, item, task):
        return None
    mask = _region(model, shape, item, task)
    x, y, w, h = cv2.boundingRect(mask)
    if not w or not h:
        return None
    result = dict(box=[x, y, x+w, y+h], class_id=item.class_id)
    if task in ("segment", "obb"):
        contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if task == "segment":
            if len(contours)!=1 or cv2.contourArea(contours[0]) < 1:
                raise ValueError(f"目标 {index} 被裁成多块或面积太小，请调整校正范围。")
            result["polygon"] = contours[0].reshape(-1,2).tolist()
        else:
            (cx,cy),(rw,rh),angle = cv2.minAreaRect(np.concatenate(contours))
            if min(rw,rh) <= 0:
                raise ValueError(f"目标 {index} 的旋转框太小。")
            result.update(box=[cx-rw/2,cy-rh/2,cx+rw/2,cy+rh/2], angle=angle)
    return result


def project_annotations(model, shape, items, task, dims=3, count=0, *, allow_empty=False, first_index=1):
    width, height = model.size
    projected = []
    outside = 0
    hidden = 0
    for index, item in enumerate(items, first_index):
        result = projected_region(model, shape, item, task, index)
        if result is None:
            outside += 1
            continue
        if task == "pose":
            keys, visibility = [], []
            for j, point in enumerate(item.keypoints):
                target = model.map(point) if point is not None else None
                if target is not None and all(-1e-4 <= v <= lim-1+1e-4 for v,lim in zip(target, model.size)):
                    keys.append(np.clip(target, 0, [width-1, height-1]).tolist())
                    visibility.append(1 if j < len(item.keypoint_visibility) and item.keypoint_visibility[j]==1 else 2)
                else:
                    if point is not None:
                        hidden += 1
                    keys.append(None)
                    visibility.append(0)
            if not any(k is not None for k in keys):
                raise ValueError(f"目标 {index} 在校正图中没有可用训练点，请调整校正范围或补点。")
            result.update(keypoints=keys, keypoint_visibility=visibility, pose_closed=item.pose_closed)
        projected.append(result)
    if not projected and allow_empty:
        return [], outside, hidden
    if not projected:
        raise ValueError("校正范围内没有目标，无法生成训练标签。若只需要图片，请点「仅导出 PNG」。")
    if task == "pose":
        validate_pose(projected, dims, count)
    return projected, outside, hidden


def save_rectified(parent: Path, image, model, labels, task, classes, dims=3):
    suffix = f"_{len(labels[0]['keypoints'])}x{dims}" if task == "pose" else ""
    root = parent / f"rectified_{task}{suffix}"
    if any(not 0 <= item["class_id"] < len(classes) for item in labels):
        raise ValueError("类别编号不在当前类别列表内。")
    root.mkdir(parents=True, exist_ok=True)
    names = root / "classes.txt"
    if names.exists():
        if names.read_text(encoding="utf-8-sig").splitlines() != list(classes):
            raise ValueError("导出目录中的类别或顺序不同，请另选目录。")
    else:
        with names.open("x", encoding="utf-8") as f:
            f.write("\n".join(classes)+"\n")
    rgb = model.warp(image)
    w,h = model.size
    corners = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    sample = save_sample(root, rgb, task, labels, corners, corners, np.eye(3), classes, pose_dims=dims)
    return root, sample
