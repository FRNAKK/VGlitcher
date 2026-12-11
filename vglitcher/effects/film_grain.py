"""Film grain — random per-pixel noise overlaid onto the image."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, BoolParam, FloatParam, IntParam
from vglitcher.registry import register_effect

_NOISE_SCALE = 80.0  # stddev in 0-255 units at amount=1.0


@register_effect
class FilmGrain(BaseEffect):
    name: str = "film_grain"
    label: str = "Film Grain"
    category: str = "Analog & Broadcast"
    description: str = "Random per-pixel noise overlaid onto the image, like film grain or sensor noise."
    params: tuple = (
        FloatParam(
            "amount",
            "Amount",
            0.0,
            1.0,
            0.15,
            step=0.01,
            help="How much noise to blend in — 0 is clean, 1 is heavily grainy.",
        ),
        BoolParam(
            "monochrome",
            "Monochrome",
            True,
            help="Use the same noise value across R/G/B (classic film grain) instead of independent "
            "per-channel noise (color noise).",
        ),
        IntParam(
            "seed",
            "Seed",
            0,
            999_999,
            0,
            intensity="none",
            help="Random seed for the noise pattern — same seed reproduces the same grain.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        amount = float(values["amount"])
        monochrome = bool(values["monochrome"])
        rng = np.random.default_rng(int(values["seed"]))
        h, w = img.shape[:2]

        if monochrome:
            noise = rng.normal(0.0, 1.0, size=(h, w, 1)).astype(np.float32)
            noise = np.repeat(noise, 3, axis=2)
        else:
            noise = rng.normal(0.0, 1.0, size=(h, w, 3)).astype(np.float32)

        out = img.astype(np.float32)
        out[..., :3] += noise * amount * _NOISE_SCALE
        return np.clip(out, 0, 255).astype(np.uint8)
