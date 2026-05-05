from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def create_vietocr_predictor(config_name: str, weights: Path | None, device: str) -> Any:
    try:
        from vietocr.tool.config import Cfg
        from vietocr.tool.predictor import Predictor
    except ImportError as exc:
        raise RuntimeError("Missing VietOCR. Install vietocr before recognition.") from exc

    config = Cfg.load_config_from_name(config_name)
    config["device"] = device
    if weights is not None:
        config["weights"] = str(weights)
        config["cnn"]["pretrained"] = False
    return Predictor(config)


def recognize_crop(predictor: Any, crop_bgr: np.ndarray) -> str:
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return str(predictor.predict(Image.fromarray(crop_rgb))).strip()

