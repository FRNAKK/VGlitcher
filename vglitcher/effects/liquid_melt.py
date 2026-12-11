"""Liquid melt — feedback resampling where each pixel drifts by its own current red value."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, FloatParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class LiquidMelt(BaseEffect):
    name: str = "liquid_melt"
    label: str = "Liquid Melt"
    category: str = "Pixel Displacement"
    description: str = (
        "Feedback melt: each iteration resamples every pixel from a position offset by "
        "its own current red-channel value, then blends into the next frame, producing "
        "a flowing liquid-like distortion (unlike the static per-row shift of Pixel Drift)."
    )
    params: tuple = (
        IntParam(
            "iterations",
            "Iterations",
            0,
            100,
            15,
            help="How many feedback resampling steps to run — more means more melting (and slower).",
        ),
        FloatParam(
            "strength",
            "Strength",
            0.0,
            50.0,
            10.0,
            help="How far pixels can displace horizontally based on their red value.",
        ),
        FloatParam(
            "blend",
            "Blend",
            0.0,
            1.0,
            0.5,
            help="How much each iteration commits to the newly resampled frame vs. the previous one.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        iterations = int(values["iterations"])
        if iterations <= 0:
            return img.copy()

        strength = np.float32(values["strength"])
        blend = np.float32(values["blend"])
        h, w = img.shape[:2]
        out = img.astype(np.float32)
        yy, xx = np.mgrid[0:h, 0:w]

        for _ in range(iterations):
            offset = (out[..., 0] / np.float32(255.0) - np.float32(0.5)) * np.float32(2.0) * strength
            new_xx = np.clip(xx + offset, 0, w - 1).astype(np.int64)
            sampled = out[yy, new_xx]
            out = out * (np.float32(1.0) - blend) + sampled * blend

        return np.clip(out, 0, 255).astype(np.uint8)
