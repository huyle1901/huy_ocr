#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect invoice regions with YOLO and save crop/json/viz outputs."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Input image path or folder of images.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to YOLO weights (.pt).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/yolo_detect"),
        help="Directory for output files.",
    )
    parser.add_argument(
        "--invoice-class-id",
        type=int,
        default=None,
        help="Filter detections by class id. Leave empty if your model has one class only.",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.7, help="IoU threshold for NMS.")
    parser.add_argument("--imgsz", type=int, default=1024, help="Inference image size.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Inference device, for example: cpu, 0, 0,1. Leave empty for auto.",
    )
    parser.add_argument(
        "--select-mode",
        choices=["confidence", "area"],
        default="confidence",
        help="Pick the main invoice box by confidence or area.",
    )
    parser.add_argument(
        "--save-all-crops",
        action="store_true",
        help="Save crops for every detection, not only the selected one.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subfolders when --source is a directory.",
    )
    return parser.parse_args()


def collect_images(source: Path, recursive: bool) -> list[Path]:
    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f"Unsupported image extension: {source.suffix}")
        return [source]

    if not source.is_dir():
        raise FileNotFoundError(f"Source not found: {source}")

    glob_pattern = "**/*" if recursive else "*"
    images = [
        p
        for p in source.glob(glob_pattern)
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    images.sort()
    return images


def image_id(image_path: Path, source_path: Path) -> str:
    if source_path.is_dir():
        rel = image_path.relative_to(source_path)
        return "__".join(rel.with_suffix("").parts)
    return image_path.stem


def clamp_bbox(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[int, int, int, int]:
    left = max(0, min(int(round(x1)), w - 1))
    top = max(0, min(int(round(y1)), h - 1))
    right = max(0, min(int(round(x2)), w - 1))
    bottom = max(0, min(int(round(y2)), h - 1))
    if right <= left:
        right = min(w - 1, left + 1)
    if bottom <= top:
        bottom = min(h - 1, top + 1)
    return left, top, right, bottom


def draw_boxes(image_bgr: Any, detections: list[dict[str, Any]]) -> Any:
    canvas = image_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        label = f'{det["class_name"]} {det["confidence"]:.3f}'
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 220, 50), 2)
        cv2.putText(
            canvas,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (40, 220, 50),
            2,
            cv2.LINE_AA,
        )
    return canvas


def choose_main_detection(
    detections: list[dict[str, Any]], select_mode: str
) -> tuple[int | None, dict[str, Any] | None]:
    if not detections:
        return None, None

    if select_mode == "area":
        sorted_items = sorted(
            enumerate(detections),
            key=lambda item: item[1]["area"],
            reverse=True,
        )
    else:
        sorted_items = sorted(
            enumerate(detections),
            key=lambda item: item[1]["confidence"],
            reverse=True,
        )
    selected_index, selected = sorted_items[0]
    return selected_index, selected


def main() -> None:
    args = parse_args()

    if args.weights.exists():
        weights = str(args.weights)
    elif args.weights.is_absolute() or args.weights.parent != Path("."):
        raise FileNotFoundError(f"Model weights not found: {args.weights}")
    else:
        weights = str(args.weights)
        print(f"[INFO] Local weights not found. Letting Ultralytics download/load: {weights}")

    image_paths = collect_images(args.source, recursive=args.recursive)
    if not image_paths:
        raise RuntimeError("No images found in source.")

    out_json = args.output_dir / "json"
    out_viz = args.output_dir / "viz"
    out_crop = args.output_dir / "crop"
    out_crop_all = args.output_dir / "crop_all"
    out_json.mkdir(parents=True, exist_ok=True)
    out_viz.mkdir(parents=True, exist_ok=True)
    out_crop.mkdir(parents=True, exist_ok=True)
    if args.save_all_crops:
        out_crop_all.mkdir(parents=True, exist_ok=True)

    model = YOLO(weights)
    detected_count = 0

    for image_path in image_paths:
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"[WARN] Cannot read image: {image_path}")
            continue

        h, w = img.shape[:2]
        result = model.predict(
            source=img,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )[0]

        names = result.names
        detections: list[dict[str, Any]] = []

        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls.item())
                if args.invoice_class_id is not None and cls_id != args.invoice_class_id:
                    continue

                conf = float(box.conf.item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                bx1, by1, bx2, by2 = clamp_bbox(x1, y1, x2, y2, w=w, h=h)
                area = (bx2 - bx1) * (by2 - by1)
                if isinstance(names, dict):
                    class_name = names.get(cls_id, str(cls_id))
                elif isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
                    class_name = str(names[cls_id])
                else:
                    class_name = str(cls_id)

                detections.append(
                    {
                        "class_id": cls_id,
                        "class_name": class_name,
                        "confidence": conf,
                        "bbox_xyxy": [bx1, by1, bx2, by2],
                        "area": area,
                    }
                )

        img_id = image_id(image_path, args.source)
        selected_index, selected = choose_main_detection(detections, args.select_mode)

        if selected is not None:
            x1, y1, x2, y2 = selected["bbox_xyxy"]
            crop = img[y1:y2, x1:x2]
            if crop.size > 0:
                cv2.imwrite(str(out_crop / f"{img_id}_best.jpg"), crop)
                detected_count += 1

        if args.save_all_crops:
            for i, det in enumerate(detections):
                x1, y1, x2, y2 = det["bbox_xyxy"]
                crop = img[y1:y2, x1:x2]
                if crop.size > 0:
                    cv2.imwrite(str(out_crop_all / f"{img_id}_det{i}.jpg"), crop)

        viz = draw_boxes(img, detections)
        cv2.imwrite(str(out_viz / f"{img_id}.jpg"), viz)

        payload = {
            "image_path": str(image_path),
            "image_size": {"width": w, "height": h},
            "num_detections": len(detections),
            "selected_detection_index": selected_index,
            "selected_detection": selected,
            "detections": detections,
        }
        with (out_json / f"{img_id}.json").open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        print(
            f"[OK] {image_path.name}: detections={len(detections)} "
            f"selected={selected_index}"
        )

    print(
        f"\nDone. Images with selected invoice: {detected_count}/{len(image_paths)}.\n"
        f"Output directory: {args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
