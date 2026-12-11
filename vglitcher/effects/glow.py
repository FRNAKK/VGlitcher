"""Glow / bloom — bright areas bleed soft light onto their surroundings.

Uses Pillow's GaussianBlur (already a project dependency) rather than
hand-rolling a convolution.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from vglitcher.base import BaseEffect, FloatParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class Glow(BaseEffect):
    name: str = "glow"
    label: str = "Glow"
    category: str = "Analog & Broadcast"
    description: str = (
        "Bright areas bleed soft light onto their surroundings, like an overexposed bloom filter."
    )
    params: tuple = (
        IntParam(
            "threshold",
            "Threshold",
            0,
            255,
            180,
            intensity="inverted",
            help="Brightness above which pixels contribute to the glow — lower thresholds make "
            "more of the image glow.",
        ),
        IntParam(
            "blur_radius", "Blur radius (px)", 1, 60, 12, help="How far the glow spreads."
        ),
        FloatParam(
            "strength",
            "Strength",
            0.0,
            2.0,
            0.8,
            step=0.05,
            help="How strongly the glow adds back onto the image.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        threshold = int(values["threshold"])
        radius = int(values["blur_radius"])
        strength = float(values["strength"])

        rgb = img[..., :3].astype(np.float32)
        luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        mask = np.clip((luma - threshold) / max(1.0, 255 - threshold), 0.0, 1.0)
        bright = np.clip(rgb * mask[..., None], 0, 255).astype(np.uint8)

        blurred = Image.fromarray(bright, mode="RGB").filter(ImageFilter.GaussianBlur(radius=radius))
        glow = np.asarray(blurred).astype(np.float32)

        out = img.copy()
        out[..., :3] = np.clip(rgb + glow * strength, 0, 255).astype(np.uint8)
        return out
