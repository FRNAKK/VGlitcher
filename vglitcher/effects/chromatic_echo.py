"""Chromatic echo — layered, fading offset copies of the image."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, EnumParam, FloatParam, IntParam
from vglitcher.registry import register_effect

_DIRECTION_UNITS = {
    "horizontal": (1, 0),
    "vertical": (0, 1),
    "diagonal": (1, 1),
}


@register_effect
class ChromaticEcho(BaseEffect):
    name: str = "chromatic_echo"
    label: str = "Chromatic Echo"
    category: str = "Analog & Broadcast"
    description: str = (
        "Stacks faded, offset copies of the image on top of itself for a ghosting/echo trail."
    )
    params: tuple = (
        IntParam("count", "Echo count", 1, 8, 3, help="How many offset copies get layered."),
        IntParam(
            "spacing", "Spacing (px)", 1, 60, 10, help="Pixel offset between each successive echo."
        ),
        FloatParam(
            "decay",
            "Decay",
            0.1,
            0.95,
            0.6,
            step=0.05,
            help="How strongly each echo persists — higher keeps the trail visible longer and busier.",
        ),
        EnumParam(
            "direction",
            "Direction",
            ("horizontal", "vertical", "diagonal"),
            "horizontal",
            help="Direction each successive echo is offset in.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        count = int(values["count"])
        spacing = int(values["spacing"])
        decay = float(values["decay"])
        dx_unit, dy_unit = _DIRECTION_UNITS[values["direction"]]

        base_rgb = img[..., :3].astype(np.float32)
        acc = base_rgb.copy()
        total_weight = 1.0
        for i in range(1, count + 1):
            offset = spacing * i
            shifted = np.roll(base_rgb, (dy_unit * offset, dx_unit * offset), axis=(0, 1))
            weight = decay**i
            acc += shifted * weight
            total_weight += weight

        out = img.copy()
        out[..., :3] = (acc / total_weight).astype(np.uint8)
        return out
