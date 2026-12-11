"""Hue / Saturation — rotate hues and push or drain color.

Uses Pillow's HSV conversion rather than a hand-rolled RGB↔HSV: it's already
a dependency, it's C-fast, and hue rotation falls out of uint8 wraparound.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from vglitcher.base import BaseEffect, FloatParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class HueSaturation(BaseEffect):
    name: str = "hue_saturation"
    label: str = "Hue / Saturation"
    category: str = "Color & Tone"
    description: str = (
        "Rotates every hue around the color wheel and scales saturation and brightness — "
        "for recoloring a piece wholesale or draining it to near-monochrome."
    )
    params: tuple = (
        IntParam(
            "hue",
            "Hue shift (deg)",
            -180,
            180,
            0,
            help="Rotation around the color wheel — ±180° swaps every color for its opposite.",
        ),
        FloatParam(
            "saturation",
            "Saturation",
            0.0,
            3.0,
            1.0,
            step=0.05,
            intensity="none",
            help="Color intensity — 0 is greyscale, 1 unchanged, above 1 oversaturated.",
        ),
        FloatParam(
            "brightness",
            "Brightness",
            0.0,
            3.0,
            1.0,
            step=0.05,
            intensity="none",
            help="Overall value multiplier — 1 leaves brightness alone.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        hue = int(values["hue"])
        saturation = float(values["saturation"])
        brightness = float(values["brightness"])
        if hue == 0 and saturation == 1.0 and brightness == 1.0:
            return img.copy()

        hsv = np.array(Image.fromarray(img[..., :3], mode="RGB").convert("HSV"))
        # Hue is a uint8 angle (0..255 = 0..360°); uint8 addition wraps, which
        # is exactly the wraparound a hue rotation needs.
        hsv[..., 0] = (hsv[..., 0].astype(np.int16) + round(hue * 255 / 360)) % 256
        if saturation != 1.0:
            hsv[..., 1] = np.clip(hsv[..., 1].astype(np.float32) * saturation, 0, 255).astype(np.uint8)
        if brightness != 1.0:
            hsv[..., 2] = np.clip(hsv[..., 2].astype(np.float32) * brightness, 0, 255).astype(np.uint8)

        out = img.copy()
        out[..., :3] = np.array(Image.fromarray(hsv, mode="HSV").convert("RGB"))
        return out
