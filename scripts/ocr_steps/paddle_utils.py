from __future__ import annotations

import json
from typing import Any


def require_paddle_class(class_name: str) -> Any:
    try:
        import paddleocr
    except ImportError as exc:
        raise RuntimeError(
            "Missing PaddleOCR. Install paddlepaddle + paddleocr before running this step."
        ) from exc

    try:
        return getattr(paddleocr, class_name)
    except AttributeError as exc:
        raise RuntimeError(
            f"Installed paddleocr does not expose {class_name}. "
            "Use PaddleOCR 3.x module APIs or adapt this script to your version."
        ) from exc


def result_payload(result: Any) -> dict[str, Any]:
    payload = getattr(result, "json", None)
    if callable(payload):
        payload = payload()
    if isinstance(payload, str):
        payload = json.loads(payload)
    if isinstance(payload, dict):
        return payload.get("res", payload)
    if isinstance(result, dict):
        return result.get("res", result)
    raise TypeError(f"Unsupported Paddle result type: {type(result)!r}")

