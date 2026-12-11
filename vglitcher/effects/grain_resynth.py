"""Grain Resynth — replaces grid cells with the best-matching nearby cell.

Inspired by `granularresynth` (`tsulej/generateme`, Unlicense), which does a
brute-force nearest-neighbor grain search over the whole image — impractical
to vectorize at full fidelity. This keeps the "self-similarity" idea but caps
each grain's search to a small random candidate set (a fixed K, not exposed
as a parameter) so the whole match is one batch of vectorized numpy ops
instead of an O(grains^2) search.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, FloatParam, IntParam
from vglitcher.registry import register_effect

_CANDIDATES_PER_GRAIN = 8


@register_effect
class GrainResynth(BaseEffect):
    name: str = "grain_resynth"
    label: str = "Grain Resynth"
    category: str = "Pixel Displacement"
    description: str = (
        "Splits the image into a grid of grains and replaces a fraction of them with "
        "the closest-matching (by average color) grain from a handful of random "
        "candidates elsewhere in the image — a self-similarity reshuffle."
    )
    params: tuple = (
        IntParam(
            "grain_size",
            "Grain size (px)",
            4,
            64,
            16,
            intensity="inverted",
            help="Size of each square grain — smaller grains make the reshuffle more chaotic.",
        ),
        FloatParam(
            "amount",
            "Amount",
            0.0,
            1.0,
            0.3,
            step=0.05,
            help="Fraction of grains replaced by their best-matching candidate.",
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
        grain = int(values["grain_size"])
        amount = float(values["amount"])
        rng = np.random.default_rng(int(values["seed"]))

        h, w = img.shape[:2]
        gh, gw = h // grain, w // grain
        if gh < 2 or gw < 2 or amount <= 0.0:
            return img.copy()

        ch, cw = gh * grain, gw * grain
        cropped = img[:ch, :cw, :3].astype(np.float32)
        grains = (
            cropped.reshape(gh, grain, gw, grain, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(gh * gw, grain, grain, 3)
        )
        n = gh * gw
        features = grains.mean(axis=(1, 2))

        num_replace = int(round(amount * n))
        if num_replace <= 0:
            return img.copy()
        targets = rng.choice(n, size=num_replace, replace=False)
        candidates = rng.integers(0, n, size=(num_replace, _CANDIDATES_PER_GRAIN))

        cand_feats = features[candidates]
        target_feats = features[targets][:, None, :]
        dist = np.sum((cand_feats - target_feats) ** 2, axis=2)
        best = np.argmin(dist, axis=1)
        chosen = candidates[np.arange(num_replace), best]

        new_grains = grains.copy()
        new_grains[targets] = grains[chosen]
        out_cropped = (
            new_grains.reshape(gh, gw, grain, grain, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(ch, cw, 3)
        )

        out = img.copy()
        out[:ch, :cw, :3] = np.clip(out_cropped, 0, 255).astype(np.uint8)
        return out
