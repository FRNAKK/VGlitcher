"""Slice shift — displace random horizontal or vertical slabs."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, EnumParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class SliceShift(BaseEffect):
    name: str = "slice_shift"
    label: str = "Slice Shift"
    category: str = "Pixel Displacement"
    description: str = (
        "Displaces random horizontal or vertical slabs of the image, a classic "
        "data-corruption look."
    )
    params: tuple = (
        IntParam("count", "Slice count", 1, 200, 30, help="Number of slices to displace."),
        IntParam(
            "max_shift",
            "Max shift (px)",
            1,
            500,
            40,
            help="Maximum displacement, in pixels, applied to any slice.",
        ),
        IntParam(
            "max_thickness",
            "Max thickness (px)",
            1,
            200,
            12,
            help="Maximum thickness, in pixels, of each slice.",
        ),
        EnumParam(
            "direction",
            "Direction",
            ("horizontal", "vertical"),
            "horizontal",
            help="Slice and shift horizontally or vertically.",
        ),
        IntParam(
            "seed",
            "Seed",
            0,
            9999,
            0,
            intensity="none",
            help="Random seed — same seed and settings always reproduce the same result.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        out = img.copy()
        rng = np.random.default_rng(int(values["seed"]))
        count = int(values["count"])
        max_shift = int(values["max_shift"])
        max_thick = int(values["max_thickness"])
        horizontal = values["direction"] == "horizontal"
        h, w = out.shape[:2]
        axis_len = h if horizontal else w

        for _ in range(count):
            start = int(rng.integers(0, axis_len))
            thickness = int(rng.integers(1, max_thick + 1))
            end = min(axis_len, start + thickness)
            shift = int(rng.integers(-max_shift, max_shift + 1))
            if horizontal:
                out[start:end] = np.roll(out[start:end], shift, axis=1)
            else:
                out[:, start:end] = np.roll(out[:, start:end], shift, axis=0)
        return out
