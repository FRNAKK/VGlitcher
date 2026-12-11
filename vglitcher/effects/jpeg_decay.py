"""JPEG decay — round-trip through JPEG repeatedly to accumulate artifacts."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image

from vglitcher.base import BaseEffect, IntParam
from vglitcher.registry import register_effect


@register_effect
class JpegDecay(BaseEffect):
    name: str = "jpeg_decay"
    label: str = "JPEG Decay"
    category: str = "Corruption & Compression"
    description: str = (
        "Repeatedly round-trips the image through low-quality JPEG compression "
        "to accumulate compression artifacts."
    )
    params: tuple = (
        IntParam(
            "quality",
            "Quality",
            1,
            95,
            15,
            intensity="inverted",
            help="JPEG quality used on each pass — lower values introduce artifacts faster.",
        ),
        IntParam(
            "iterations", "Iterations", 1, 30, 5, help="Number of compression round-trips to apply."
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        quality = int(values["quality"])
        iterations = max(1, int(values["iterations"]))
        rgb = img[..., :3]
        alpha = img[..., 3:4]
        current = Image.fromarray(rgb, mode="RGB")
        for _ in range(iterations):
            buf = io.BytesIO()
            current.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            current = Image.open(buf).convert("RGB")
        decayed = np.asarray(current, dtype=np.uint8)
        return np.concatenate([decayed, alpha], axis=2)
