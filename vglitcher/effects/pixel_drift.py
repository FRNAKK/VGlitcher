"""Pixel drift — per-row random horizontal drift, smoothed."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, EnumParam, IntParam
from vglitcher.registry import register_effect


def _smooth(noise: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return noise
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(noise, kernel, mode="same")


@register_effect
class PixelDrift(BaseEffect):
    name: str = "pixel_drift"
    label: str = "Pixel Drift"
    category: str = "Pixel Displacement"
    description: str = (
        "Drifts each row or column horizontally by a smoothed random amount, "
        "like a signal losing sync."
    )
    params: tuple = (
        IntParam(
            "max_drift",
            "Max drift (px)",
            1,
            200,
            25,
            help="Maximum horizontal displacement, in pixels, applied to any row/column.",
        ),
        IntParam(
            "smoothness",
            "Smoothness",
            1,
            64,
            8,
            intensity="inverted",
            help="Size of the smoothing window over the random drift — higher values give slower, wavier drift.",
        ),
        EnumParam(
            "axis",
            "Drift along",
            ("rows", "columns"),
            "rows",
            help="Whether drift is applied per row or per column.",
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
        max_drift = int(values["max_drift"])
        smoothness = int(values["smoothness"])
        rows_mode = values["axis"] == "rows"
        h, w = img.shape[:2]
        n = h if rows_mode else w
        noise = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
        offsets = (_smooth(noise, smoothness) * max_drift).astype(np.int32)

        out = np.empty_like(img)
        if rows_mode:
            for y in range(h):
                out[y] = np.roll(img[y], int(offsets[y]), axis=0)
        else:
            for x in range(w):
                out[:, x] = np.roll(img[:, x], int(offsets[x]), axis=0)
        return out
