"""Kaleidoscope — mirrors one quarter of the image across both axes."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, EnumParam
from vglitcher.registry import register_effect


@register_effect
class Kaleidoscope(BaseEffect):
    name: str = "kaleidoscope"
    label: str = "Kaleidoscope"
    category: str = "Geometric & Optical"
    description: str = (
        "Mirrors one quarter of the image across both axes for a 4-fold symmetric "
        "kaleidoscope pattern."
    )
    params: tuple = (
        EnumParam(
            "source",
            "Source quadrant",
            ("top_left", "top_right", "bottom_left", "bottom_right"),
            "top_left",
            help="Which quarter of the image gets mirrored to fill the other three.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        h, w = img.shape[:2]
        cy, cx = h // 2, w // 2
        source = values["source"]

        if source == "top_left":
            tile = img[:cy, :cx]
        elif source == "top_right":
            tile = img[:cy, w - cx :]
        elif source == "bottom_left":
            tile = img[h - cy :, :cx]
        else:
            tile = img[h - cy :, w - cx :]

        th, tw = tile.shape[:2]
        out = img.copy()
        out[:th, :tw] = tile
        out[:th, w - tw :] = tile[:, ::-1]
        out[h - th :, :tw] = tile[::-1, :]
        out[h - th :, w - tw :] = tile[::-1, ::-1]
        return out
