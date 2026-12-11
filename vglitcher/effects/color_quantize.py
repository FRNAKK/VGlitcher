"""Color quantize — reduce bit depth per channel (posterize)."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, IntParam
from vglitcher.registry import register_effect


@register_effect
class ColorQuantize(BaseEffect):
    name: str = "color_quantize"
    label: str = "Color Quantize"
    category: str = "Color & Tone"
    description: str = (
        "Reduces the bit depth of each color channel, producing a posterized, banded look."
    )
    params: tuple = (
        IntParam(
            "bits",
            "Bits per channel",
            1,
            8,
            3,
            intensity="inverted",
            help="Bits kept per channel — lower values mean coarser color banding.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        bits = max(1, min(8, int(values["bits"])))
        shift = 8 - bits
        mask = np.uint8(~((1 << shift) - 1) & 0xFF)
        out = img.copy()
        out[..., :3] = img[..., :3] & mask
        return out
