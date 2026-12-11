"""Image lens — radial displacement driven by one of the image's own channels."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, EnumParam, FloatParam
from vglitcher.registry import register_effect

_CHANNEL_INDEX = {"red": 0, "green": 1, "blue": 2}


@register_effect
class ImageLens(BaseEffect):
    name: str = "image_lens"
    label: str = "Image Lens"
    category: str = "Pixel Displacement"
    description: str = (
        "Uses one of the image's own color channels as a height field to push "
        "pixels radially outward from the center, like a content-driven lens "
        "distortion or heat haze."
    )
    params: tuple = (
        EnumParam(
            "channel", "Driving channel", ("red", "green", "blue"), "red",
            help="Which color channel of the source image drives the displacement field.",
        ),
        EnumParam(
            "curve", "Response curve", ("linear", "power", "sine"), "linear",
            help="Curve applied to the driving channel before scaling the displacement.",
        ),
        FloatParam(
            "strength", "Strength (px)", 0.0, 100.0, 25.0,
            help="Maximum radial displacement, in pixels, at full channel intensity.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        h, w = img.shape[:2]
        idx = _CHANNEL_INDEX[values["channel"]]
        field = img[..., idx].astype(np.float64) / 255.0

        curve = values["curve"]
        if curve == "power":
            field = field ** 2
        elif curve == "sine":
            field = (np.sin(field * np.pi - np.pi / 2) + 1) / 2

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        cy, cx = h / 2.0, w / 2.0
        dir_x = xx - cx
        dir_y = yy - cy
        norm = np.sqrt(dir_x ** 2 + dir_y ** 2) + 1e-6

        strength = float(values["strength"])
        disp = field * strength
        src_x = np.clip(xx + dir_x / norm * disp, 0, w - 1).astype(np.int64)
        src_y = np.clip(yy + dir_y / norm * disp, 0, h - 1).astype(np.int64)
        return img[src_y, src_x]
