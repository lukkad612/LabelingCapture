"""Prepare the matching source tree inside a new PyInstaller distribution."""
from __future__ import annotations

import argparse
from base64 import urlsafe_b64encode
import hashlib
from importlib.metadata import distribution, version, PackageNotFoundError
from pathlib import Path
import platform
import shutil
from zipfile import ZipFile, ZIP_DEFLATED


PYTHON_SOURCES = {
    "ultralytics": "ultralytics", "ultralytics-platform": "ultralytics_platform",
    "ultralytics-thop": "thop", "pynput": "pynput",
}
BUILD_PACKAGES = (
    *PYTHON_SOURCES, "PySide6-Essentials", "shiboken6", "numpy", "opencv-python", "mss",
    "torch", "torchvision", "onnx", "protobuf", "ml_dtypes", "pyinstaller", "pyinstaller-hooks-contrib",
)


def bundle_dependencies(destination: Path):
    """Copy only RECORD-verified source, package data, metadata and notices."""
    destination.mkdir()
    versions = [f"# Python {platform.python_version()} ({platform.system()} {platform.machine()})"]
    for name in BUILD_PACKAGES:
        try:
            versions.append(f"{name}=={version(name)}")
        except PackageNotFoundError:
            continue
    (destination / "versions.txt").write_text("\n".join(versions) + "\n", encoding="utf-8")
    for name, package in PYTHON_SOURCES.items():
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            continue
        with ZipFile(destination / f"{name}-{dist.version}.zip", "w", ZIP_DEFLATED) as archive:
            for entry in dist.files or ():
                if ".." in entry.parts or entry.is_absolute() or "__pycache__" in entry.parts:
                    continue
                info = entry.parts[0].endswith(".dist-info")
                if info:
                    if entry.name not in {"METADATA", "entry_points.txt"} and "licenses" not in entry.parts:
                        continue
                elif entry.parts[0] != package or entry.suffix in {".pyc", ".pyo"}:
                    continue
                data = entry.locate().read_bytes()
                digest = urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
                if not entry.hash or entry.hash.mode != "sha256" or digest != entry.hash.value:
                    raise ValueError(f"Package file does not match its wheel RECORD: {entry}")
                archive.writestr(entry.as_posix(), data)
            if f"{package}/__init__.py" not in archive.namelist():
                raise ValueError(f"Missing source for {package}")


def prepare(root: Path, payload: Path):
    root, payload = root.resolve(), payload.resolve()
    if payload == root or not (payload / "LabelingCapture.exe").is_file():
        raise ValueError("Select a built LabelingCapture distribution directory.")
    target = payload / "Source"
    target.mkdir(exist_ok=False)
    for path in (*root.glob("*.py"), *root.glob("requirements*.txt"), root / "labeling.spec",
                 root / "config.example.json", root / ".gitignore"):
        shutil.copy2(path, target)
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md", "README.md"):
        shutil.copy2(root / name, target)
        shutil.copy2(root / name, payload)
    for folder in ("tests", "picture", "installer", "third_party_licenses"):
        shutil.copytree(root / folder, target / folder,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.tmp"))
    # Only distribute weights actually embedded in this build.
    runtime_models = payload / "_internal" / "models"
    for model in runtime_models.glob("*/*.pt"):
        dest = target / "models" / model.relative_to(runtime_models)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model, dest)
    bundle_dependencies(target / "third_party_sources")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload", type=Path)
    print(prepare(Path(__file__).parent, parser.parse_args().payload))
