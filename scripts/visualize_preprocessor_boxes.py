#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw preprocessor invoice polygon annotations on images."
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("data_raw/train_images"),
        help="Directory containing source images.",
    )
    parser.add_argument(
        "--txt-dir",
        type=Path,
        default=Path("preprocessor/txt"),
        help="Directory containing annotation txt files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/preprocessor_bbox_preview"),
        help="Directory for visualized images.",
    )
    parser.add_argument("--limit", type=int, default=20, help="Number of images to draw.")
    parser.add_argument(
        "--contact-sheet",
        action="store_true",
        help="Also save a grid image with all visualizations.",
    )
    return parser.parse_args()


def parse_polygon(txt_path: Path) -> list[tuple[float, float]]:
    raw = txt_path.read_text(encoding="utf-8").strip()
    points = ast.literal_eval(f"[{raw}]")
    if len(points) != 4:
        raise ValueError(f"Expected 4 points, got {len(points)} in {txt_path}")
    return [(float(x), float(y)) for x, y in points]


def collect_pairs(image_dir: Path, txt_dir: Path, limit: int) -> list[tuple[Path, Path]]:
    images = {
        p.stem: p
        for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    txts = {p.stem: p for p in txt_dir.glob("*.txt")}
    stems = sorted(set(images) & set(txts))
    return [(images[stem], txts[stem]) for stem in stems[:limit]]


def draw_annotation(image_path: Path, txt_path: Path, output_path: Path) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    polygon = parse_polygon(txt_path)

    draw.line(polygon + [polygon[0]], fill=(0, 255, 80), width=5)
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    draw.rectangle((min(xs), min(ys), max(xs), max(ys)), outline=(255, 60, 40), width=3)

    label = image_path.name
    draw.rectangle((8, 8, min(image.width - 8, 8 + len(label) * 9), 34), fill=(0, 0, 0))
    draw.text((12, 12), label, fill=(255, 255, 255), font=ImageFont.load_default())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=95)
    return image


def make_contact_sheet(images: list[Image.Image], output_path: Path, thumb_width: int = 320) -> None:
    if not images:
        return

    thumbs: list[Image.Image] = []
    for image in images:
        ratio = thumb_width / image.width
        thumb_height = max(1, int(image.height * ratio))
        thumbs.append(image.resize((thumb_width, thumb_height)))

    cols = 4
    rows = (len(thumbs) + cols - 1) // cols
    cell_height = max(t.height for t in thumbs)
    sheet = Image.new("RGB", (cols * thumb_width, rows * cell_height), "white")

    for i, thumb in enumerate(thumbs):
        x = (i % cols) * thumb_width
        y = (i // cols) * cell_height
        sheet.paste(thumb, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=95)


def main() -> None:
    args = parse_args()
    pairs = collect_pairs(args.image_dir, args.txt_dir, args.limit)
    if not pairs:
        raise RuntimeError("No image/txt pairs found.")

    visualized: list[Image.Image] = []
    for image_path, txt_path in pairs:
        out_path = args.output_dir / f"{image_path.stem}_bbox.jpg"
        image = draw_annotation(image_path, txt_path, out_path)
        visualized.append(image)
        print(f"[OK] {image_path.name} <- {txt_path.name} -> {out_path}")

    if args.contact_sheet:
        sheet_path = args.output_dir / "contact_sheet.jpg"
        make_contact_sheet(visualized, sheet_path)
        print(f"[OK] contact sheet -> {sheet_path}")

    print(f"\nDone. Wrote {len(pairs)} visualizations to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
