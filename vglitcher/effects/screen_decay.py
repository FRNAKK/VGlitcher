"""Screen decay — repeatedly copies a small region and pastes it back shifted, xscreensaver-style."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, IntParam
from vglitcher.registry import register_effect


@register_effect
class ScreenDecay(BaseEffect):
    name: str = "screen_decay"
    label: str = "Screen Decay"
    category: str = "Pixel Displacement"
    description: str = (
        "Repeatedly copies a small random region and pastes it back shifted slightly "
        "downward, accumulating into a melting/decaying screen-burn look."
    )
    params: tuple = (
        IntParam(
            "iterations",
            "Iterations",
            0,
            500,
            120,
            help="How many small regions get copied and re-pasted shifted — more means more decay.",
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
        iterations = int(values["iterations"])
        out = img.copy()
        if iterations <= 0:
            return out

        rng = np.random.default_rng(int(values["seed"]))
        h, w = out.shape[:2]
        max_region = max(4, min(h, w) // 8)

        for _ in range(iterations):
            rh = int(rng.integers(2, max_region + 1))
            rw = int(rng.integers(2, max_region + 1))
            rh = min(rh, h)
            rw = min(rw, w)
            y = int(rng.integers(0, h - rh + 1))
            x = int(rng.integers(0, w - rw + 1))
            region = out[y:y + rh, x:x + rw].copy()

            # Shift proportional to the region's own height — a fixed 1-3px
            # shift (the original value here) mostly re-pastes a region on
            # top of itself, invisible except at sharp edges; scaling with
            # `rh` keeps the "melt" visible across region sizes/resolutions.
            dy = int(rng.integers(max(1, rh // 3), max(2, rh // 2) + 1))
            dx = int(rng.integers(-2, 3))
            dest_y = min(h - rh, y + dy)
            dest_x = max(0, min(w - rw, x + dx))
            out[dest_y:dest_y + rh, dest_x:dest_x + rw] = region

        return out
