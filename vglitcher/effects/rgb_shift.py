"""RGB shift — chromatic aberration by offsetting R/B planes."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, IntParam
from vglitcher.registry import register_effect


@register_effect
class RGBShift(BaseEffect):
    name: str = "rgb_shift"
    label: str = "RGB Shift"
    category: str = "Analog & Broadcast"
    description: str = (
        "Chromatic aberration — offsets the red, green and blue channels independently."
    )
    params: tuple = (
        IntParam("r_dx", "Red dx", -100, 100, 8, help="Horizontal offset applied to the red channel."),
        IntParam("r_dy", "Red dy", -100, 100, 0, help="Vertical offset applied to the red channel."),
        IntParam("g_dx", "Green dx", -100, 100, 0, help="Horizontal offset applied to the green channel."),
        IntParam("g_dy", "Green dy", -100, 100, 0, help="Vertical offset applied to the green channel."),
        IntParam("b_dx", "Blue dx", -100, 100, -8, help="Horizontal offset applied to the blue channel."),
        IntParam("b_dy", "Blue dy", -100, 100, 0, help="Vertical offset applied to the blue channel."),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        out = img.copy()
        out[..., 0] = np.roll(img[..., 0], (int(values["r_dy"]), int(values["r_dx"])), axis=(0, 1))
        out[..., 1] = np.roll(img[..., 1], (int(values["g_dy"]), int(values["g_dx"])), axis=(0, 1))
        out[..., 2] = np.roll(img[..., 2], (int(values["b_dy"]), int(values["b_dx"])), axis=(0, 1))
        return out
