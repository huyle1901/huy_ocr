#!/usr/bin/env python3
from pathlib import Path
import argparse

import cv2
from PIL import Image

from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor


def create_recognizer(device="mps"):
    config = Cfg.load_config_from_name("vgg_transformer")
    config["device"] = device
    return Predictor(config)


def recognize_crop(crop_path: Path, predictor) -> str:
    image = cv2.imread(str(crop_path))
    if image is None:
        return ""

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(image)

    return predictor.predict(image).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--text-crops-dir",
        type=Path,
        default=Path("outputs/invoice_ocr_textbox/text_crops"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/invoice_ocr_recognition_only"),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    txt_dir = args.output_dir / "txt"
    txt_dir.mkdir(parents=True, exist_ok=True)

    predictor = create_recognizer(args.device)

    invoice_dirs = sorted(p for p in args.text_crops_dir.iterdir() if p.is_dir())

    if args.limit is not None:
        invoice_dirs = invoice_dirs[: args.limit]

    for invoice_dir in invoice_dirs:
        lines = []

        crop_paths = sorted(invoice_dir.glob("*.jpg"))

        for crop_path in crop_paths:
            text = recognize_crop(crop_path, predictor)
            lines.append(text)

        txt_path = txt_dir / f"{invoice_dir.name}.txt"
        txt_path.write_text("\n".join(lines), encoding="utf-8")

        print(f"[OK] {invoice_dir.name}: {len(lines)} lines -> {txt_path}")


if __name__ == "__main__":
    main()
