"""PNG Glitch — corrupts a simulated PNG "Sub" scanline filter before reconstruction."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, FloatParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class PngGlitch(BaseEffect):
    name: str = "png_glitch"
    label: str = "PNG Glitch"
    category: str = "Corruption & Compression"
    description: str = (
        "Simulates real PNG scanline-filter corruption: each row is delta-encoded against the "
        "pixel to its left (the PNG 'Sub' predictor), a few of those deltas are corrupted, then "
        "the row is reconstructed — the corruption cascades as a color-bleed streak across the "
        "rest of the row."
    )
    params: tuple = (
        FloatParam(
            "corruption",
            "Corruption",
            0.0,
            1.0,
            0.02,
            step=0.005,
            help="Fraction of Sub-filtered bytes that get a random offset before reconstruction; "
            "the cascade makes even small values look glitchy.",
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
        corruption = float(values["corruption"])
        rng = np.random.default_rng(int(values["seed"]))

        rgb = img[..., :3].astype(np.int64)
        filt = rgb.copy()
        filt[:, 1:] -= rgb[:, :-1]

        if corruption > 0.0:
            mask = rng.random(filt.shape) < corruption
            n = int(mask.sum())
            if n:
                filt[mask] += rng.integers(-128, 128, size=n)

        recon = np.cumsum(filt, axis=1) % 256
        out = img.copy()
        out[..., :3] = recon.astype(np.uint8)
        return out
