from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_images(path: Path, limit: int | None) -> list[Path]:
    if path.is_file():
        images = [path]
    elif path.is_dir():
        images = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    else:
        raise FileNotFoundError(f"Crop path not found: {path}")

    if limit is not None:
        images = images[:limit]
    if not images:
        raise RuntimeError(f"No images found in {path}")
    return images


def ensure_output_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "oriented": output_dir / "oriented",
        "deskewed": output_dir / "deskewed",
        "viz": output_dir / "viz",
        "json": output_dir / "json",
        "txt": output_dir / "txt",
        "text_crops": output_dir / "text_crops",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value

