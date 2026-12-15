"""Inspect YOLO datasets and prepare configuration files without moving samples."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from label_schema import pose_options, resolve_pose, sidecar_shape, yaml_shape

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_NAMES = {"train": "train", "val": "val", "valid": "val", "test": "test"}


IMAGE_DIRS = ("images", "image", "imgs", "img")
LABEL_DIRS = ("labels", "label", "lab", "labs")


def image_folder(path):
    return next((p for p in (path, *path.parents) if p.name.lower() in IMAGE_DIRS), None)


def dataset_root(path: Path) -> Path:
    folder = image_folder(path)
    root = folder.parent if folder else path
    if root.name.lower() in SPLIT_NAMES and any(
        (root.parent / key / name).is_dir() for key in SPLIT_NAMES
        if key != root.name.lower() for name in IMAGE_DIRS
    ):
        return root.parent
    return root


def image_folders(root):
    direct = [root / name for name in IMAGE_DIRS if (root / name).is_dir()]
    nested = [root / key / name for key in SPLIT_NAMES for name in IMAGE_DIRS
              if (root / key / name).is_dir()]
    folders = direct or nested
    if (direct and nested) or len({p.parent for p in folders}) != len(folders):
        raise ValueError("同时找到多个图片目录，请选择单一数据集或具体图片文件夹。")
    return folders


def label_folders(parent):
    return [parent / name for name in LABEL_DIRS if (parent / name).is_dir()]


def paired_label(image, folder=None, dirs=None):
    folder = folder or image_folder(image.parent)
    if folder is None:
        return image.with_suffix(".txt")
    relative = image.relative_to(folder).with_suffix(".txt")
    if dirs is None:
        dirs = label_folders(folder.parent)
    if not dirs:
        default = "lab" if folder.name.lower() in ("image", "img") else "labels"
        return folder.parent / default / relative
    if len(dirs) == 1:
        return dirs[0] / relative
    matches = [d / relative for d in dirs if (d / relative).is_file()]
    if len(matches) != 1:
        raise ValueError(f"{image} 对应多个可能的标签目录，请明确保留一个目录后重试。")
    return matches[0]


def _images(selected):
    return (p for p in selected.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())


def _pairs_in(folder, selected):
    dirs = label_folders(folder.parent)
    for image in _images(selected):
        relative = image.relative_to(folder)
        key = folder.parent.name.lower()
        if key not in SPLIT_NAMES and len(relative.parts) > 1:
            key = relative.parts[0].lower()
        yield image, paired_label(image, folder, dirs), SPLIT_NAMES.get(key, "")


def image_label_pairs(root: Path):
    folders = image_folders(root)
    if not folders:
        raise ValueError("请选择包含 images、image 或 train/image 等目录的数据集。")
    for folder in folders:
        yield from _pairs_in(folder, folder)


def import_paths(entries):
    paths = {}
    for entry in entries:
        path = Path(entry)
        if path.is_dir():
            if image_folders(path):
                for image, label, _ in sorted(image_label_pairs(path)):
                    paths[image] = label
            elif (folder := image_folder(path)):
                for image, label, _ in sorted(_pairs_in(folder, path)):
                    paths[image] = label
            else:
                for image in sorted(_images(path)):
                    local = image.with_suffix(".txt")
                    paths[image] = local if local.is_file() else paired_label(image, path)
        elif path.suffix.lower() in IMAGE_SUFFIXES:
            label = paired_label(path)
            if path not in paths or label.is_file():
                paths[path] = label if image_folder(path.parent) or label.is_file() else None
    if not paths:
        raise ValueError("目录中没有图片，请拖入数据集、图片目录或图片文件。")
    return [str(p) for p in paths], {str(p): label for p, label in paths.items() if label}


def needs_yolo_layout(image, label):
    folder = next((p for p in image.parents if p.name == "images"), None)
    expected = folder.with_name("labels") / image.relative_to(folder) if folder else image
    return expected.with_suffix(".txt") != label


def _check_row(line, task, nc, dimensions=0):
    fields = line.split()
    if not fields[0].isascii() or not fields[0].isdigit() or int(fields[0]) >= nc:
        raise ValueError(f"类别 ID {fields[0]} 超出 0–{nc-1} 范围")
    try:
        values = [float(value) for value in fields[1:]]
    except ValueError:
        raise ValueError("坐标必须是数字") from None
    size = len(values)
    if any(not math.isfinite(v) or not 0 <= v <= 2 for v in values):
        raise ValueError("坐标超出范围或不是有限数字")
    candidates = set()
    if all(v <= 1 for v in values):
        if size == 4 and min(values[2:4]) > 0:
            candidates.add(("detect", 0, 0))
        if size == 8:
            candidates.add(("obb", 0, 0))
        if size >= 6 and size % 2 == 0:
            candidates.add(("segment", 0, 0))
    for k, d in pose_options(values):
        if not dimensions or dimensions == d:
            candidates.add(("pose", k, d))
    valid = {opt for opt in candidates if task == "auto" or opt[0] == task}
    if not valid:
        if task == "pose" and size == 4:
            raise ValueError("只有 5 列检测框，没有训练关键点。请补点或切换到 detect。")
        raise ValueError(f"与 {task} 格式不符，实际 {size+1} 列。请核对坐标、框宽高及关键点可见度。")
    return valid


@dataclass
class ExportPlan:
    root: Path
    files: dict[str, str]
    summary: str
    yaml_name: str
    task: str = ""


def prepare_export(root: Path, names: list[str], task: str, yaml_name: str,
                   classes_txt: bool, lists: bool, val_percent: int = 20,
                   include_missing: bool = False, stop=lambda: False, dimensions=0) -> ExportPlan:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError("请选择已有的数据集目录。")
    if not names or any(not n.strip() or "\n" in n or "\r" in n for n in names) or len(set(names)) != len(names):
        raise ValueError("类别须每行一个，不能有空行或重名。")
    files = {}
    if classes_txt:
        files["classes.txt"] = "\n".join(names) + "\n"
    if not yaml_name and not lists:
        if not classes_txt:
            raise ValueError("请至少选择一种输出文件。")
        return ExportPlan(root, files, f"将按 ID 顺序导出 {len(names)} 个类别。", "")
    root = dataset_root(root)
    if yaml_name not in ("", "data.yaml", "data.yml") or not 1 <= val_percent < 100:
        raise ValueError("配置名称或验证集比例无效。")
    groups = {key: [] for key in ("train", "val", "test", "")}
    custom_layout = False
    missing = empty = labeled = keypoints = 0
    seen = set()
    seen_images = set()
    positives = set()
    issues = []
    candidates = None
    possible_pose = False
    hint = yaml_shape(root)
    for image, label, split in image_label_pairs(root):
        if stop():
            raise InterruptedError("已停止检查")
        if label in seen or image.resolve() in seen_images:
            raise ValueError(f"图片重复或多张图片共用标签，请检查 {image.relative_to(root)}")
        custom_layout |= needs_yolo_layout(image, label)
        seen.add(label)
        seen_images.add(image.resolve())
        if not label.is_file():
            missing += 1
            if not include_missing and split != "test":
                continue
        else:
            try:
                raw = label.read_bytes()
                lines = raw.decode("utf-8-sig").splitlines()
                local_shape = sidecar_shape(label, raw) if task in ("pose", "auto") else None
            except UnicodeError:
                raise ValueError(f"{label.name} 不是 UTF-8 文本。") from None
            if not any(row.strip() for row in lines):
                empty += 1
            else:
                labeled += 1
                positives.add(image)
            for number, row in enumerate(lines, 1):
                if not row.strip():
                    continue
                try:
                    options = _check_row(row, task, len(names), dimensions)
                    possible_pose |= any(name == "pose" for name, _, _ in options)
                    if local_shape and dimensions and local_shape[1] != dimensions:
                        raise ValueError("所选点格式和该标签保存的点格式不同，请核对 XY / XYV。")
                    if local_shape and ("pose", *local_shape) in options:
                        options = {("pose", *local_shape)}
                    shared = options if candidates is None else candidates & options
                    if not shared:
                        raise ValueError(f"关键点数量不一致或任务、格式混用，本行 {len(row.split())} 列。")
                    candidates = shared
                except ValueError as error:
                    issues.append(f"{label.relative_to(root)} 第 {number} 行 · {error}")
                    if len(issues) >= 5:
                        raise ValueError("\n".join(issues)) from None
        groups[split].append(image)
    if issues:
        raise ValueError("\n".join(issues))
    if not seen:
        raise ValueError("未找到支持的图片。请选择具体数据集目录。")
    if candidates:
        if task == "auto" and possible_pose and candidates == {("segment", 0, 0)}:
            raise ValueError("可能混用了不同点数的姿态标签。若均为多边形，请手动选择分割任务后再次检查。")
        layouts = {(k, d) for name, k, d in candidates if name == "pose"}
        if len(candidates) == 1:
            task, keypoints, dimensions = next(iter(candidates))
        elif layouts and (hint in layouts or len(layouts) == len(candidates)):
            task = "pose"
            keypoints, dimensions = resolve_pose(layouts, hint)
        else:
            choices = " / ".join(sorted({name for name, _, _ in candidates}))
            raise ValueError(f"列数同时符合 {choices}，无法唯一识别，请在「训练任务」选择实际类型后再检查。")
    if groups[""] and (groups["train"] or groups["val"]):
        raise ValueError("同时发现已划分和未划分的图片。请先统一目录结构，避免训练集和验证集混用。")
    flat = groups.pop("")
    has_val_folder = any((folder / v).is_dir() or folder.parent.name.lower() == v
                         for folder in image_folders(root) for v in ("val", "valid"))
    auto = bool(flat) or (groups["train"] and not groups["val"] and not has_val_folder)
    if auto:
        samples = sorted(flat or groups["train"])
        if len(samples) < 2:
            raise ValueError("至少需要 2 张可用图片，才能分别生成训练集与验证集。")
        random.Random(42).shuffle(samples)
        count = min(len(samples)-1, max(1, round(len(samples)*val_percent/100)))
        groups["val"], groups["train"] = samples[:count], samples[count:]
        # Keep scarce labeled examples in training. With two or more, cover both splits.
        for dst, src in (("train", "val"), ("val", "train")):
            if positives.isdisjoint(groups[dst]):
                candidates = [i for i, p in enumerate(groups[src]) if p in positives]
                if len(candidates) >= (1 if dst == "train" else 2):
                    i = candidates[0]
                    groups[dst][0], groups[src][i] = groups[src][i], groups[dst][0]
    if not groups["train"] or not groups["val"]:
        raise ValueError(f"训练集或验证集没有可用图片。共发现 {missing} 张缺少标签的图片，请检查目录和标注。")
    if task == "pose" and not keypoints:
        raise ValueError("未找到有效的 Pose 关键点，无法推断 kpt_shape。")
    if positives.isdisjoint(groups["train"]):
        raise ValueError("训练集中没有已标注的目标，请先保存标注或检查数据集划分。")
    config = {"path": root.as_posix()}
    for key, entries in groups.items():
        if not entries:
            continue
        # List paths are relative to the manifest, as required by YOLO.
        manifest = f"{key}.txt"
        options = [folder if folder.parent.name.lower() == name else folder / name
                   for folder in image_folders(root)
                   for name, split in SPLIT_NAMES.items() if split == key]
        directory = next((p for p in options if p.is_dir() and all(x.is_relative_to(p) for x in entries)), None)
        if lists or auto or missing or directory is None:
            files[manifest] = "".join("./" + p.relative_to(root).as_posix() + "\n" for p in sorted(entries))
            config[key] = manifest
        else:
            config[key] = directory.relative_to(root).as_posix()
    config.update(nc=len(names), names=names)
    if keypoints:
        config["kpt_shape"] = [keypoints, dimensions]
    if yaml_name:
        files[yaml_name] = "".join(f"{key}: {json.dumps(value, ensure_ascii=False)}\n"
                                  for key, value in config.items())
    mode = "按比例划分" if auto else "沿用原有划分"
    summary = (f"{task} · {mode} · 训练 {len(groups['train'])} 张 · 验证 {len(groups['val'])} 张 · 测试 {len(groups['test'])} 张\n"
               f"有标注 {labeled} 张 · 空标签 {empty} 张 · 缺少标签 {missing} 张")
    if keypoints:
        summary += f" · {keypoints} 点 {'XYV' if dimensions == 3 else 'XY'} · {5+keypoints*dimensions} 列"
    if custom_layout:
        summary += "\n自定义目录 · 内置训练会临时复制配对数据。外部 YOLO 请使用标准 images / labels 目录。"
    if hint and (keypoints, dimensions) != hint:
        summary += f"\n注意，原配置 kpt_shape 为 {list(hint)}，将按实际标签生成新配置。"
    if positives.isdisjoint(groups["val"]):
        summary += "\n注意，验证集没有标注目标，无法评估检测效果。"
    if auto and any((root / name).exists() for name in ("train.txt", "val.txt")):
        summary += "\n将重新划分图片，覆盖清单会替换原有分组。"
    return ExportPlan(root, files, summary, yaml_name, task)


def publish_export(plan: ExportPlan, expected: dict[str, bytes | None]) -> None:
    """Stage the complete set, check approved originals and restore on partial failure."""
    staged = {}
    backups = {}
    written = []
    try:
        for name, content in plan.files.items():
            target = plan.root / name
            if target.is_symlink() or (target.exists() and not target.is_file()):
                raise ValueError(f"无法覆盖特殊路径 {name}")
            with NamedTemporaryFile(dir=plan.root, delete=False, suffix=".tmp") as stream:
                staged[name] = Path(stream.name)
                stream.write(content.encode("utf-8"))
            if expected[name] is not None:
                with NamedTemporaryFile(dir=plan.root, delete=False, suffix=".tmp") as stream:
                    backups[name] = Path(stream.name)
                    stream.write(expected[name])
        for name in plan.files:
            target = plan.root / name
            if (target.read_bytes() if target.exists() else None) != expected[name]:
                raise ValueError(f"{name} 已被其他程序修改，请重新预览。")
            staged[name].replace(target)
            written.append(name)
    except Exception:
        for name in reversed(written):
            target = plan.root / name
            if name in backups:
                backups.pop(name).replace(target)
            else:
                target.unlink(missing_ok=True)
        raise
    finally:
        for path in (*staged.values(), *backups.values()):
            path.unlink(missing_ok=True)
