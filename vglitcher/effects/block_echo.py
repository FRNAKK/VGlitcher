"""Block echo — stamp copies of small rectangular blocks at random offsets."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, IntParam
from vglitcher.registry import register_effect


@register_effect
class BlockEcho(BaseEffect):
    name: str = "block_echo"
    label: str = "Block Echo"
    category: str = "Pixel Displacement"
    description: str = (
        "Stamps copies of small rectangular blocks at randomly offset positions, "
        "echoing chunks of the image over themselves."
    )
    params: tuple = (
        IntParam("count", "Echo count", 1, 500, 40, help="How many blocks get copied and re-stamped."),
        IntParam(
            "block_size", "Block size (px)", 4, 256, 32, help="Size in pixels of each copied square block."
        ),
        IntParam(
            "max_offset",
            "Max offset (px)",
            1,
            500,
            60,
            help="Maximum distance a stamped copy can be displaced from its source.",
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
        rng = np.random.default_rng(int(values["seed"]))
        count = int(values["count"])
        block = int(values["block_size"])
        max_off = int(values["max_offset"])
        h, w = img.shape[:2]
        if h <= block or w <= block:
            return img.copy()

        out = img.copy()
        for _ in range(count):
            sy = int(rng.integers(0, h - block))
            sx = int(rng.integers(0, w - block))
            dy_offset = int(rng.integers(-max_off, max_off + 1))
            dx_offset = int(rng.integers(-max_off, max_off + 1))
            dy = max(0, min(h - block, sy + dy_offset))
            dx = max(0, min(w - block, sx + dx_offset))
            out[dy:dy + block, dx:dx + block] = img[sy:sy + block, sx:sx + block]
        return out
