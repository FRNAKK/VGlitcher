"""Sharpen / Blur — one knob for softening or crisping an image.

Both directions come straight from Pillow's filters (already a dependency),
so there's no convolution written by hand here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from vglitcher.base import BaseEffect, EnumParam, FloatParam, IntParam
from vglitcher.registry import register_effect

MODES = ("blur", "sharpen")


@register_effect
class SharpenBlur(BaseEffect):
    name: str = "sharpen_blur"
    label: str = "Sharpen / Blur"
    category: str = "Color & Tone"
    description: str = (
        "Softens an image with a gaussian blur, or crisps it with an unsharp mask — useful "
        "both as a finishing touch and as a way to soften one layer under a harsher one."
    )
    params: tuple = (
        EnumParam(
            "mode",
            "Mode",
            MODES,
            "blur",
            help="Blur softens; sharpen runs an unsharp mask to exaggerate edges.",
        ),
        FloatParam(
            "radius",
            "Radius",
            0.0,
            20.0,
            2.0,
            step=0.5,
            help="Size of the blur, in pixels — also the radius of the sharpening halo.",
        ),
        IntParam(
            "strength",
            "Strength",
            0,
            300,
            150,
            help="Sharpening amount (percent). Ignored in blur mode.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        mode = values["mode"]
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        radius = float(values["radius"])
        if radius <= 0.0:
            return img.copy()

        pil = Image.fromarray(img, mode="RGBA")
        if mode == "blur":
            filtered = pil.filter(ImageFilter.GaussianBlur(radius=radius))
        else:
            filtered = pil.filter(
                ImageFilter.UnsharpMask(radius=radius, percent=int(values["strength"]), threshold=0)
            )
        return np.array(filtered)
