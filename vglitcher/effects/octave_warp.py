"""Octave warp — layered multi-octave sine coordinate warp, toroidal wrap."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, FloatParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class OctaveWarp(BaseEffect):
    name: str = "octave_warp"
    label: str = "Octave Warp"
    category: str = "Geometric & Optical"
    description: str = (
        "Warps the image with several stacked octaves of sine displacement at "
        "different frequencies and phases, each weaker than the last, wrapping "
        "toroidally for an organic, layered ripple."
    )
    params: tuple = (
        IntParam(
            "depth", "Octaves", 1, 6, 3,
            help="Number of stacked sine octaves — more octaves give a more complex warp.",
        ),
        FloatParam(
            "amplitude", "Amplitude (px)", 0.0, 100.0, 20.0,
            help="Base displacement amplitude, in pixels, for the first octave.",
        ),
        IntParam(
            "seed", "Seed", 0, 9999, 0, intensity="none",
            help="Random seed for the per-octave phase jitter.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        h, w = img.shape[:2]
        depth = int(values["depth"])
        amplitude = float(values["amplitude"])
        rng = np.random.default_rng(int(values["seed"]))

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        dx = np.zeros((h, w))
        dy = np.zeros((h, w))
        for o in range(depth):
            freq = 2 ** o
            phase_x, phase_y = rng.uniform(0, 2 * np.pi, size=2)
            amp = amplitude / (o + 1)
            dx += amp * np.sin(2 * np.pi * freq * yy / h + phase_x)
            dy += amp * np.sin(2 * np.pi * freq * xx / w + phase_y)

        src_x = (xx + dx).astype(np.int64) % w
        src_y = (yy + dy).astype(np.int64) % h
        return img[src_y, src_x]
