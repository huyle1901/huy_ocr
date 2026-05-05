#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import random
import shutil
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split invoice images and convert 4-point annotations to YOLO labels."
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("data_raw/train_images"),
        help="Directory containing labeled training images.",
    )
    parser.add_argument(
        "--txt-dir",
        type=Path,
        default=Path("preprocessor/txt"),
        help="Directory containing 4-point invoice annotation txt files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data_train_yolo"),
        help="YOLO dataset output directory.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic split.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Clear existing images/labels in output train/val folders before writing.",
    )
    return parser.parse_args()


def parse_polygon(txt_path: Path) -> list[tuple[float, float]]:
    raw = txt_path.read_text(encoding="utf-8").strip()
    points = ast.literal_eval(f"[{raw}]")
    if len(points) != 4:
        raise ValueError(f"Expected 4 points in {txt_path}, got {len(points)}")
    return [(float(x), float(y)) for x, y in points]


def collect_pairs(image_dir: Path, txt_dir: Path) -> list[tuple[Path, Path]]:
    images = [
        p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]

    pairs: list[tuple[Path, Path]] = []
    missing_labels: list[Path] = []
    for image_path in images:
        txt_path = txt_dir / f"{image_path.stem}.txt"
        if txt_path.exists():
            pairs.append((image_path, txt_path))
        else:
            missing_labels.append(image_path)

    if missing_labels:
        print(f"[WARN] Images without labels: {len(missing_labels)}")

    pairs.sort(key=lambda item: item[0].name)
    return pairs


def clear_split_dirs(output_dir: Path) -> None:
    for rel in ("images/train", "images/val", "labels/train", "labels/val"):
        target = output_dir / rel
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)


def ensure_split_dirs(output_dir: Path) -> None:
    for rel in ("images/train", "images/val", "labels/train", "labels/val"):
        (output_dir / rel).mkdir(parents=True, exist_ok=True)


def polygon_to_yolo_label(
    polygon: list[tuple[float, float]], image_width: int, image_height: int
) -> str:
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]

    x_min = max(0.0, min(xs))
    y_min = max(0.0, min(ys))
    x_max = min(float(image_width), max(xs))
    y_max = min(float(image_height), max(ys))

    box_w = max(0.0, x_max - x_min)
    box_h = max(0.0, y_max - y_min)
    if box_w == 0 or box_h == 0:
        raise ValueError("Zero-area bounding box")

    x_center = (x_min + box_w / 2) / image_width
    y_center = (y_min + box_h / 2) / image_height
    norm_w = box_w / image_width
    norm_h = box_h / image_height

    return f"0 {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n"


def write_data_yaml(output_dir: Path) -> None:
    content = f"""path: {output_dir.resolve()}
train: images/train
val: images/val
names:
  0: invoice
"""
    (output_dir / "data.yaml").write_text(content, encoding="utf-8")


def write_split(
    pairs: list[tuple[Path, Path]], output_dir: Path, split: str
) -> tuple[int, int]:
    written = 0
    skipped = 0
    for image_path, txt_path in pairs:
        try:
            with Image.open(image_path) as image:
                image_width, image_height = image.size
            polygon = parse_polygon(txt_path)
            label = polygon_to_yolo_label(polygon, image_width, image_height)
        except Exception as exc:
            print(f"[WARN] Skip {image_path.name}: {exc}")
            skipped += 1
            continue

        image_out = output_dir / "images" / split / image_path.name
        label_out = output_dir / "labels" / split / f"{image_path.stem}.txt"
        shutil.copy2(image_path, image_out)
        label_out.write_text(label, encoding="utf-8")
        written += 1

    return written, skipped


def main() -> None:
    args = parse_args()
    if not 0 < args.val_ratio < 1:
        raise ValueError("--val-ratio must be between 0 and 1")

    pairs = collect_pairs(args.image_dir, args.txt_dir)
    if not pairs:
        raise RuntimeError("No image/txt pairs found.")

    rng = random.Random(args.seed)
    rng.shuffle(pairs)

    val_count = max(1, round(len(pairs) * args.val_ratio))
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]

    if args.overwrite:
        clear_split_dirs(args.output_dir)
    else:
        ensure_split_dirs(args.output_dir)

    train_written, train_skipped = write_split(train_pairs, args.output_dir, "train")
    val_written, val_skipped = write_split(val_pairs, args.output_dir, "val")
    write_data_yaml(args.output_dir)

    print("\nDone.")
    print(f"Total pairs: {len(pairs)}")
    print(f"Train: {train_written} written, {train_skipped} skipped")
    print(f"Val: {val_written} written, {val_skipped} skipped")
    print(f"Data YAML: {(args.output_dir / 'data.yaml').resolve()}")


if __name__ == "__main__":
    main()
