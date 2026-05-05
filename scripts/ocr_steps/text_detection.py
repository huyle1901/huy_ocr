from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ocr_steps.io_utils import to_jsonable
from ocr_steps.paddle_utils import require_paddle_class, result_payload


def create_text_detector(model_name: str, device: str | None) -> Any:
    model_cls = require_paddle_class("TextDetection")
    kwargs: dict[str, Any] = {"model_name": model_name}
    if device:
        kwargs["device"] = device
    return model_cls(**kwargs)


def detect_text_polys(
    image_path: Path, detector: Any, limit_side_len: int
) -> tuple[list[np.ndarray], list[float], dict[str, Any]]:
    output = list(
        detector.predict(str(image_path), batch_size=1, limit_side_len=limit_side_len)
    )
    payload = result_payload(output[0])
    polys_raw = payload.get("dt_polys", [])
    scores_raw = payload.get("dt_scores", [])
    polys = [np.asarray(poly, dtype=np.float32) for poly in polys_raw]
    scores = [float(score) for score in scores_raw]
    return polys, scores, to_jsonable(payload)


def crop_poly(image: np.ndarray, poly: np.ndarray, pad: int = 2) -> np.ndarray:
    rect = _order_points(poly)
    tl, tr, br, bl = rect
    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_width = max(1, int(round(max(width_a, width_b))))
    max_height = max(1, int(round(max(height_a, height_b))))
    dst = np.array(
        [[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (max_width, max_height))
    if pad <= 0:
        return warped
    return cv2.copyMakeBorder(
        warped, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )


def sort_polys_reading_order(polys: list[np.ndarray]) -> list[int]:
    if not polys:
        return []

    items: list[tuple[int, float, float, float]] = []
    heights: list[float] = []
    for idx, poly in enumerate(polys):
        xs = poly[:, 0]
        ys = poly[:, 1]
        height = float(max(1.0, ys.max() - ys.min()))
        heights.append(height)
        items.append((idx, float((ys.min() + ys.max()) / 2.0), float(xs.min()), height))

    row_threshold = max(8.0, float(np.median(heights)) * 0.7)
    items.sort(key=lambda item: item[1])

    rows: list[list[tuple[int, float, float, float]]] = []
    for item in items:
        if not rows or abs(item[1] - np.mean([r[1] for r in rows[-1]])) > row_threshold:
            rows.append([item])
        else:
            rows[-1].append(item)

    order: list[int] = []
    for row in rows:
        row.sort(key=lambda item: item[2])
        order.extend(item[0] for item in row)
    return order


def draw_text_viz(
    image: np.ndarray, polys: list[np.ndarray], scores: list[float]
) -> np.ndarray:
    canvas = image.copy()
    for i, poly in enumerate(polys):
        points = poly.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [points], isClosed=True, color=(40, 220, 50), thickness=2)
        label = f"{i + 1}"
        if i < len(scores):
            label += f" {scores[i]:.2f}"
        x = int(poly[:, 0].min())
        y = max(18, int(poly[:, 1].min()) - 6)
        cv2.putText(
            canvas,
            label,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (40, 220, 50),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _order_points(points: np.ndarray) -> np.ndarray:
    pts = points.astype("float32")
    rect = np.zeros((4, 2), dtype="float32")
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(sums)]
    rect[2] = pts[np.argmax(sums)]
    rect[1] = pts[np.argmin(diffs)]
    rect[3] = pts[np.argmax(diffs)]
    return rect
