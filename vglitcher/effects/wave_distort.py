"""Wave distortion — sinusoidal displacement per row or column."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, EnumParam, FloatParam, IntParam
from vglitcher.registry import register_effect


def _shift_along(img: np.ndarray, offsets: np.ndarray, axis: int) -> np.ndarray:
    out = np.empty_like(img)
    if axis == 1:
        for i in range(img.shape[0]):
            out[i] = np.roll(img[i], int(offsets[i]), axis=0)
    else:
        for j in range(img.shape[1]):
            out[:, j] = np.roll(img[:, j], int(offsets[j]), axis=0)
    return out


@register_effect
class WaveDistort(BaseEffect):
    name: str = "wave_distort"
    label: str = "Wave Distort"
    category: str = "Pixel Displacement"
    description: str = (
        "Sinusoidal displacement per row or column, warping the image like a wave."
    )
    params: tuple = (
        IntParam(
            "amplitude",
            "Amplitude (px)",
            0,
            200,
            20,
            help="Maximum displacement, in pixels, at the wave's peak.",
        ),
        FloatParam(
            "frequency",
            "Frequency (cycles)",
            0.1,
            20.0,
            2.0,
            0.1,
            help="Number of wave cycles across the image.",
        ),
        FloatParam(
            "phase",
            "Phase (rad)",
            0.0,
            6.28,
            0.0,
            0.05,
            intensity="none",
            help="Phase offset of the wave, shifting where its peaks fall.",
        ),
        EnumParam(
            "axis",
            "Distort along",
            ("rows", "columns"),
            "rows",
            help="Apply the wave along rows or columns.",
        ),
        FloatParam(
            "jitter",
            "Jitter",
            0.0,
            1.0,
            0.0,
            step=0.05,
            help="Random wobble added on top of the smooth wave — 0 keeps it perfectly sinusoidal.",
        ),
        IntParam(
            "seed",
            "Seed",
            0,
            999_999,
            0,
            intensity="none",
            help="Random seed for the jitter pattern.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        amp = int(values["amplitude"])
        freq = float(values["frequency"])
        phase = float(values["phase"])
        jitter = float(values["jitter"])
        rows_mode = values["axis"] == "rows"
        h, w = img.shape[:2]
        n = h if rows_mode else w
        idx = np.arange(n, dtype=np.float32)
        offsets = amp * np.sin(2.0 * np.pi * freq * idx / max(n, 1) + phase)
        if jitter > 0:
            rng = np.random.default_rng(int(values["seed"]))
            offsets = offsets + rng.normal(0.0, 1.0, size=n).astype(np.float32) * jitter * amp
        return _shift_along(img, offsets, axis=1 if rows_mode else 0)
