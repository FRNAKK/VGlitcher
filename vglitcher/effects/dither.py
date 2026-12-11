"""Ordered (Bayer) dithering — reduces color levels while spending a spatial
dot pattern to fake extra tones, like old limited-palette displays.

Distinct from Color Quantize (flat per-channel bit-masking, no spatial
pattern) — this is what actually makes banding look like dithering.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, IntParam
from vglitcher.registry import register_effect

_BAYER_4X4 = np.array(
    [
        [0, 8, 2, 10],
        [12, 4, 14, 6],
        [3, 11, 1, 9],
        [15, 7, 13, 5],
    ],
    dtype=np.float32,
)
_BAYER_THRESHOLD = (_BAYER_4X4 + 0.5) / 16.0


@register_effect
class Dither(BaseEffect):
    name: str = "dither"
    label: str = "Dither"
    category: str = "Color & Tone"
    description: str = (
        "Ordered (Bayer) dithering — reduces color levels using a spatial dot pattern "
        "instead of flat banding, like old limited-palette displays."
    )
    params: tuple = (
        IntParam(
            "levels",
            "Levels",
            2,
            16,
            4,
            intensity="inverted",
            help="Tonal levels per channel after dithering — fewer levels show a more "
            "visible dot pattern.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        levels = max(2, int(values["levels"]))
        h, w = img.shape[:2]
        step = 255.0 / (levels - 1)

        tiled = np.tile(_BAYER_THRESHOLD, (h // 4 + 1, w // 4 + 1))[:h, :w]

        rgb = img[..., :3].astype(np.float32)
        scaled = rgb / step
        base = np.floor(scaled)
        frac = scaled - base
        bump = (frac > tiled[..., None]).astype(np.float32)
        level = np.clip(base + bump, 0, levels - 1)

        out = img.copy()
        out[..., :3] = np.clip(level * step, 0, 255).astype(np.uint8)
        return out
