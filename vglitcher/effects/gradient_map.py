"""Gradient map — remap luminance onto a duotone/tritone palette."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, BoolParam, EnumParam, FloatParam
from vglitcher.registry import register_effect

# Shadow -> (mid) -> highlight stops, RGB 0-255.
PALETTES: dict[str, tuple[tuple[int, int, int], ...]] = {
    "sunset": ((20, 0, 60), (220, 40, 110), (255, 220, 120)),
    "ocean": ((0, 10, 40), (0, 120, 160), (200, 255, 240)),
    "toxic": ((10, 0, 30), (60, 200, 40), (240, 255, 150)),
    "infrared": ((0, 0, 40), (230, 30, 30), (255, 255, 220)),
    "bubblegum": ((40, 0, 90), (255, 60, 190), (140, 255, 255)),
    "mono_blue": ((5, 10, 40), (60, 100, 220), (230, 240, 255)),
    "gold": ((20, 10, 0), (170, 110, 20), (255, 245, 190)),
    "acid_duotone": ((120, 0, 255), (120, 0, 255), (200, 255, 0)),
}

_STRIP = 512


def _lut(palette: str, invert: bool) -> np.ndarray:
    stops = np.asarray(PALETTES[palette], dtype=np.float32)
    xs = np.linspace(0, 255, len(stops))
    grid = np.arange(256, dtype=np.float32)
    lut = np.stack([np.interp(grid, xs, stops[:, c]) for c in range(3)], axis=1)
    lut = np.rint(lut).astype(np.uint8)
    return lut[::-1] if invert else lut


@register_effect
class GradientMap(BaseEffect):
    name: str = "gradient_map"
    label: str = "Gradient Map"
    category: str = "Color & Tone"
    description: str = (
        "Replaces the colours with a duotone/tritone ramp driven by brightness: shadows get one "
        "colour, highlights another."
    )
    params: tuple = (
        EnumParam(
            "palette",
            "Palette",
            tuple(PALETTES),
            "sunset",
            help="Shadow-to-highlight colour ramp applied to the image brightness.",
        ),
        FloatParam(
            "mix",
            "Mix",
            0.0,
            1.0,
            1.0,
            help="Blend between the original colours (0) and the full gradient map (1).",
        ),
        BoolParam(
            "invert",
            "Invert ramp",
            False,
            help="Swap shadows and highlights colours.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        mix = float(values["mix"])
        lut = _lut(str(values["palette"]), bool(values["invert"]))
        weights = np.array([77, 150, 29], dtype=np.uint16)  # luma * 256
        out = img.copy()
        for y0 in range(0, img.shape[0], _STRIP):
            sl = slice(y0, y0 + _STRIP)
            rgb = img[sl, :, :3]
            luma = ((rgb.astype(np.uint16) @ weights) >> 8).astype(np.uint8)
            mapped = lut[luma]
            if mix >= 1.0:
                out[sl, :, :3] = mapped
            else:
                blend = rgb.astype(np.float32) + (mapped.astype(np.float32) - rgb) * mix
                out[sl, :, :3] = np.clip(blend, 0, 255).astype(np.uint8)
        return out
