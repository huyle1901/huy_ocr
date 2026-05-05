from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ocr_steps.io_utils import to_jsonable
from ocr_steps.paddle_utils import require_paddle_class, result_payload


def create_orientation_model(model_name: str, device: str | None) -> Any:
    model_cls = require_paddle_class("DocImgOrientationClassification")
    kwargs: dict[str, Any] = {"model_name": model_name}
    if device:
        kwargs["device"] = device
    return model_cls(**kwargs)


def classify_orientation(
    image_path: Path, model: Any, min_score: float
) -> tuple[int, float | None, dict[str, Any]]:
    result = list(model.predict(str(image_path), batch_size=1))[0]
    payload = result_payload(result)
    label = _first_or_none(payload.get("label_names"))
    score = _first_or_none(payload.get("scores"))

    try:
        angle = int(str(label))
    except (TypeError, ValueError):
        angle = 0

    if score is not None and float(score) < min_score:
        angle = 0

    return angle % 360, None if score is None else float(score), to_jsonable(payload)


def rotate_for_orientation(image: np.ndarray, angle: int) -> np.ndarray:
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return image


def _first_or_none(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.flatten()[0].item() if value.size else None
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value

