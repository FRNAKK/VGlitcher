"""Seam Slice — slices the image at content-aware seams, then shifts each band.

Inspired by `imageslicer` (`tsulej/generateme`, Unlicense), which segments the
image with real Felzenszwalb graph segmentation (a sequential union-find over
every 4-connected pixel edge) — not practical in pure numpy without a new
`scipy.sparse.csgraph` dependency. This keeps the "cut where the content
naturally allows it" idea in a much cheaper form: pick horizontal seams at the
rows with the least brightness change (smooth, low-detail transitions) instead
of a fixed grid, then shift each resulting band horizontally.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, IntParam
from vglitcher.registry import register_effect


@register_effect
class SeamSlice(BaseEffect):
    name: str = "seam_slice"
    label: str = "Seam Slice"
    category: str = "Geometric & Optical"
    description: str = (
        "Cuts the image into bands at the rows with the least brightness change (natural, "
        "low-detail seams, not a fixed grid) and shifts each band horizontally by a random "
        "amount — a content-aware alternative to Slice Shift's uniform slabs."
    )
    params: tuple = (
        IntParam(
            "bands",
            "Bands",
            1,
            40,
            10,
            help="How many bands to cut the image into — more bands means more fragmented.",
        ),
        IntParam(
            "max_shift",
            "Max shift (px)",
            0,
            300,
            60,
            help="Maximum horizontal displacement applied to any band.",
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
        bands = int(values["bands"])
        max_shift = int(values["max_shift"])
        h = img.shape[0]

        num_seams = max(0, min(bands - 1, h - 2))
        out = img.copy()
        if num_seams <= 0 or max_shift <= 0:
            return out

        gray = img[..., :3].astype(np.float32).mean(axis=2)
        row_grad = np.abs(np.diff(gray, axis=0)).mean(axis=1)  # (h-1,), transition i -> i+1
        seam_rows = np.sort(np.argsort(row_grad)[:num_seams]) + 1
        bounds = np.concatenate([[0], seam_rows, [h]])

        rng = np.random.default_rng(int(values["seed"]))
        for i in range(len(bounds) - 1):
            y0, y1 = int(bounds[i]), int(bounds[i + 1])
            shift = int(rng.integers(-max_shift, max_shift + 1))
            if shift != 0:
                out[y0:y1] = np.roll(out[y0:y1], shift, axis=1)

        return out
