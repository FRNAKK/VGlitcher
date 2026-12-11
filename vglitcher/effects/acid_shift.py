"""Acid shift — per-row random horizontal roll from a lookup table, unsmoothed."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, FloatParam, IntParam
from vglitcher.registry import register_effect

_TABLE_SIZE = 512


@register_effect
class AcidShift(BaseEffect):
    name: str = "acid_shift"
    label: str = "Acid Shift"
    category: str = "Pixel Displacement"
    description: str = (
        "Rolls each scanline horizontally by a different, jagged random amount "
        "drawn from a lookup table, for a harsh VJ-style scanline tear — unlike "
        "Pixel Drift, the per-row noise is left unsmoothed."
    )
    params: tuple = (
        FloatParam(
            "strength", "Strength (px)", 0.0, 50.0, 12.0,
            help="Maximum horizontal roll, in pixels, applied to any scanline.",
        ),
        IntParam(
            "seed", "Seed", 0, 9999, 0, intensity="none",
            help="Random seed for the per-row shift lookup table.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        h, w = img.shape[:2]
        rng = np.random.default_rng(int(values["seed"]))
        table = rng.uniform(-1.0, 1.0, size=_TABLE_SIZE)

        strength = float(values["strength"])
        row_idx = (np.arange(h) * _TABLE_SIZE // max(h, 1)) % _TABLE_SIZE
        shifts = (table[row_idx] * strength).astype(np.int64)

        col_idx = (np.arange(w)[None, :] - shifts[:, None]) % w
        out = np.take_along_axis(img, col_idx[..., None], axis=1)
        if out.dtype != np.uint8:
            out = out.astype(np.uint8)
        return out
