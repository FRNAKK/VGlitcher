"""Rotate — spins the whole image around its center, same canvas size."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from vglitcher.base import BaseEffect, IntParam
from vglitcher.registry import register_effect


@register_effect
class Rotate(BaseEffect):
    name: str = "rotate"
    label: str = "Rotate"
    category: str = "Geometric & Optical"
    description: str = (
        "Rotates the whole image counter-clockwise around its center, cropped back to the "
        "original canvas with transparent corners."
    )
    params: tuple = (
        IntParam(
            "angle",
            "Angle (deg)",
            0,
            359,
            90,
            intensity="none",
            help="Counter-clockwise rotation in degrees — a direction, not a glitch amount.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        angle = int(values["angle"]) % 360
        if angle == 0:
            return img.copy()
        pil = Image.fromarray(img, mode="RGBA")
        rotated = pil.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(0, 0, 0, 0))
        return np.array(rotated)
