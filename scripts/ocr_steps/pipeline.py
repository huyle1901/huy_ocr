from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ocr_steps.deskew import estimate_skew_angle, rotate_bound
from ocr_steps.io_utils import collect_images, ensure_output_dirs, to_jsonable
from ocr_steps.orientation import (
    classify_orientation,
    create_orientation_model,
    rotate_for_orientation,
)
from ocr_steps.recognition import create_vietocr_predictor, recognize_crop
from ocr_steps.text_detection import (
    create_text_detector,
    crop_poly,
    detect_text_polys,
    draw_text_viz,
    sort_polys_reading_order,
)


@dataclass
class PipelineConfig:
    crop_dir: Path
    output_dir: Path
    device: str | None
    orientation_model: str
    det_model: str
    det_limit_side_len: int
    max_deskew_angle: float
    min_orientation_score: float
    skip_orientation: bool
    skip_detection: bool
    skip_recognition: bool
    vietocr_config: str
    vietocr_weights: Path | None
    vietocr_device: str
    limit: int | None
    min_det_score: float


def run_pipeline(config: PipelineConfig) -> None:
    images = collect_images(config.crop_dir, config.limit)
    dirs = ensure_output_dirs(config.output_dir)

    orientation_model = None
    if not config.skip_orientation:
        orientation_model = create_orientation_model(config.orientation_model, config.device)

    detector = None
    if not config.skip_detection:
        detector = create_text_detector(config.det_model, config.device)

    recognizer = None
    if not config.skip_detection and not config.skip_recognition:
        recognizer = create_vietocr_predictor(
            config.vietocr_config, config.vietocr_weights, config.vietocr_device
        )

    for image_path in images:
        result = run_one_image(
            image_path=image_path,
            dirs=dirs,
            orientation_model=orientation_model,
            detector=detector,
            recognizer=recognizer,
            config=config,
        )
        print(
            f"[OK] {image_path.name}: orientation={result['orientation']['applied_angle']} "
            f"deskew={result['deskew']['applied_angle']:.2f} "
            f"boxes={len(result['lines'])} text_lines={len(result['text'].splitlines())}"
        )

    print(f"\nDone. Output directory: {config.output_dir.resolve()}")


def run_one_image(
    image_path: Path,
    dirs: dict[str, Path],
    orientation_model: Any,
    detector: Any,
    recognizer: Any,
    config: PipelineConfig,
) -> dict[str, Any]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    image_id = image_path.stem
    image, orientation_angle, orientation_score, orientation_payload = _run_orientation_step(
        image_path=image_path,
        image=image,
        model=orientation_model,
        min_score=config.min_orientation_score,
    )

    oriented_path = dirs["oriented"] / f"{image_id}.jpg"
    cv2.imwrite(str(oriented_path), image)

    deskewed, deskew_angle = _run_deskew_step(image, config.max_deskew_angle)
    deskewed_path = dirs["deskewed"] / f"{image_id}.jpg"
    cv2.imwrite(str(deskewed_path), deskewed)

    polys: list[np.ndarray] = []
    scores: list[float] = []
    detection_payload: dict[str, Any] | None = None
    ordered_indices: list[int] = []
    texts_by_original_index: dict[int, str] = {}

    if detector is not None:
        (
            polys,
            scores,
            detection_payload,
            ordered_indices,
            texts_by_original_index,
        ) = _run_text_detection_and_recognition_step(
            image_id=image_id,
            image=deskewed,
            image_path=deskewed_path,
            crop_root=dirs["text_crops"],
            detector=detector,
            recognizer=recognizer,
            limit_side_len=config.det_limit_side_len,
            min_det_score=config.min_det_score,
        )
        viz_polys = [polys[i] for i in ordered_indices]
        viz_scores = [scores[i] for i in ordered_indices]
        viz = draw_text_viz(deskewed, viz_polys, viz_scores)
        cv2.imwrite(str(dirs["viz"] / f"{image_id}.jpg"), viz)

    lines, text = _build_lines(
        image_id=image_id,
        crop_root=dirs["text_crops"],
        ordered_indices=ordered_indices,
        polys=polys,
        scores=scores,
        texts_by_original_index=texts_by_original_index,
    )

    payload = {
        "input_path": str(image_path),
        "oriented_path": str(oriented_path),
        "deskewed_path": str(deskewed_path),
        "orientation": {
            "applied_angle": orientation_angle,
            "score": orientation_score,
            "raw": orientation_payload,
        },
        "deskew": {"applied_angle": deskew_angle},
        "text_detection": detection_payload,
        "lines": lines,
        "text": text,
    }

    with (dirs["json"] / f"{image_id}.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    (dirs["txt"] / f"{image_id}.txt").write_text(text, encoding="utf-8")
    return payload


def _run_orientation_step(
    image_path: Path,
    image: np.ndarray,
    model: Any,
    min_score: float,
) -> tuple[np.ndarray, int, float | None, dict[str, Any] | None]:
    if model is None:
        return image, 0, None, None

    angle, score, payload = classify_orientation(image_path, model, min_score)
    return rotate_for_orientation(image, angle), angle, score, payload


def _run_deskew_step(image: np.ndarray, max_deskew_angle: float) -> tuple[np.ndarray, float]:
    angle = estimate_skew_angle(image, max_deskew_angle)
    return rotate_bound(image, angle), angle


def _run_text_detection_and_recognition_step(
    image_id: str,
    image: np.ndarray,
    image_path: Path,
    crop_root: Path,
    detector: Any,
    recognizer: Any,
    limit_side_len: int,
    min_det_score: float,
) -> tuple[list[np.ndarray], list[float], dict[str, Any], list[int], dict[int, str]]:
    polys, scores, detection_payload = detect_text_polys(image_path, detector, limit_side_len)
    kept_indices = [
        i for i, score in enumerate(scores)
        if score >= min_det_score
    ]
    ordered_indices = sort_polys_reading_order([
        polys[i] for i in kept_indices
    ])
    ordered_indices = [kept_indices[i] for i in ordered_indices]
    texts_by_original_index: dict[int, str] = {}
    crop_dir = crop_root / image_id
    crop_dir.mkdir(parents=True, exist_ok=True)

    for line_no, poly_index in enumerate(ordered_indices, start=1):
        crop = crop_poly(image, polys[poly_index])
        crop_path = crop_dir / f"{line_no:03d}.jpg"
        cv2.imwrite(str(crop_path), crop)
        if recognizer is not None:
            texts_by_original_index[poly_index] = recognize_crop(recognizer, crop)

    return polys, scores, detection_payload, ordered_indices, texts_by_original_index


def _build_lines(
    image_id: str,
    crop_root: Path,
    ordered_indices: list[int],
    polys: list[np.ndarray],
    scores: list[float],
    texts_by_original_index: dict[int, str],
) -> tuple[list[dict[str, Any]], str]:
    lines: list[dict[str, Any]] = []
    text_lines: list[str] = []
    for line_no, poly_index in enumerate(ordered_indices, start=1):
        text = texts_by_original_index.get(poly_index, "")
        if text:
            text_lines.append(text)
        lines.append(
            {
                "line_no": line_no,
                "poly_index": poly_index,
                "polygon": to_jsonable(polys[poly_index]),
                "score": scores[poly_index] if poly_index < len(scores) else None,
                "text": text,
                "crop_path": str(crop_root / image_id / f"{line_no:03d}.jpg"),
            }
        )

    return lines, "\n".join(text_lines)
