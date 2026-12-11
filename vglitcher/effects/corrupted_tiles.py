"""Corrupted tiles — random rectangles flattened to a glitched solid color,
like a compressed video's macroblocks losing their real data.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, FloatParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class CorruptedTiles(BaseEffect):
    name: str = "corrupted_tiles"
    label: str = "Corrupted Tiles"
    category: str = "Corruption & Compression"
    description: str = (
        "Replaces random rectangular tiles with a single glitched color, like corrupted "
        "compression macroblocks."
    )
    params: tuple = (
        IntParam("count", "Tile count", 1, 300, 25, help="How many tiles get corrupted."),
        IntParam(
            "min_size", "Min size (px)", 4, 200, 12, help="Smallest possible tile width/height."
        ),
        IntParam(
            "max_size", "Max size (px)", 4, 400, 48, help="Largest possible tile width/height."
        ),
        FloatParam(
            "color_shift",
            "Color shift",
            0.0,
            1.0,
            0.6,
            step=0.05,
            help="How far the corrupted color drifts from the tile's own average — 0 keeps it "
            "close, 1 goes fully random.",
        ),
        IntParam(
            "seed",
            "Seed",
            0,
            999_999,
            0,
            intensity="none",
            help="Random seed — same seed and settings always reproduce the same result.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        count = int(values["count"])
        min_size = max(1, int(values["min_size"]))
        max_size = max(min_size, int(values["max_size"]))
        color_shift = float(values["color_shift"])
        rng = np.random.default_rng(int(values["seed"]))
        h, w = img.shape[:2]

        out = img.copy()
        for _ in range(count):
            tile_h = min(int(rng.integers(min_size, max_size + 1)), h)
            tile_w = min(int(rng.integers(min_size, max_size + 1)), w)
            y = int(rng.integers(0, h - tile_h + 1))
            x = int(rng.integers(0, w - tile_w + 1))

            tile = out[y : y + tile_h, x : x + tile_w, :3].astype(np.float32)
            avg_color = tile.reshape(-1, 3).mean(axis=0)
            random_color = rng.integers(0, 256, size=3).astype(np.float32)
            corrupted = avg_color * (1 - color_shift) + random_color * color_shift
            out[y : y + tile_h, x : x + tile_w, :3] = np.clip(corrupted, 0, 255).astype(np.uint8)
        return out
