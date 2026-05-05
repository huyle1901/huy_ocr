#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from ocr_steps.pipeline import PipelineConfig, run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run OCR after YOLO invoice crop: document orientation, OpenCV deskew, "
            "Paddle text detection, and optional VietOCR recognition."
        )
    )
    parser.add_argument(
        "--crop-dir",
        type=Path,
        default=Path("outputs/yolo_detect/crop"),
        help="Directory containing YOLO invoice crops.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/invoice_ocr"),
        help="Directory for preprocessed images, text crops, JSON, and TXT.",
    )
    parser.add_argument("--device", default=None, help="Paddle device, e.g. cpu or gpu:0.")
    parser.add_argument(
        "--orientation-model",
        default="PP-LCNet_x1_0_doc_ori",
        help="PaddleOCR document orientation model name.",
    )
    parser.add_argument(
        "--det-model",
        default="PP-OCRv5_server_det",
        help="PaddleOCR text detection model name.",
    )
    parser.add_argument(
        "--det-limit-side-len",
        type=int,
        default=1600,
        help="Max/limit side length for Paddle text detection.",
    )
    parser.add_argument(
        "--max-deskew-angle",
        type=float,
        default=12.0,
        help="Skip OpenCV deskew when estimated absolute angle is larger than this.",
    )
    parser.add_argument(
        "--min-orientation-score",
        type=float,
        default=0.7,
        help="Only apply 90-degree orientation correction above this confidence.",
    )
    parser.add_argument(
        "--skip-orientation",
        action="store_true",
        help="Do not run Paddle document orientation classification.",
    )
    parser.add_argument(
        "--skip-detection",
        action="store_true",
        help="Only save orientation/deskew preprocessing outputs.",
    )
    parser.add_argument(
        "--skip-recognition",
        action="store_true",
        help="Detect text boxes but do not call VietOCR.",
    )
    parser.add_argument(
        "--vietocr-config",
        default="vgg_transformer",
        help="VietOCR config name, e.g. vgg_transformer or vgg_seq2seq.",
    )
    parser.add_argument(
        "--vietocr-weights",
        type=Path,
        default=None,
        help="Optional local VietOCR weights path.",
    )
    parser.add_argument(
        "--vietocr-device",
        default="cpu",
        help="VietOCR device string, usually cpu or cuda:0.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N crops, useful for debugging.",
    )
    parser.add_argument(
        "--min-det-score",
        type=float,
        default=0.78,
        help="Minimum confidence score for Paddle text detection boxes.",
    )
    return parser.parse_args()
    


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        crop_dir=args.crop_dir,
        output_dir=args.output_dir,
        device=args.device,
        orientation_model=args.orientation_model,
        det_model=args.det_model,
        det_limit_side_len=args.det_limit_side_len,
        max_deskew_angle=args.max_deskew_angle,
        min_orientation_score=args.min_orientation_score,
        skip_orientation=args.skip_orientation,
        skip_detection=args.skip_detection,
        skip_recognition=args.skip_recognition,
        vietocr_config=args.vietocr_config,
        vietocr_weights=args.vietocr_weights,
        vietocr_device=args.vietocr_device,
        limit=args.limit,
        min_det_score=args.min_det_score,
    )
    run_pipeline(config)


if __name__ == "__main__":
    main()
