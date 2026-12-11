"""Fractalize — Mandelbrot-style escape-time iteration seeded by each pixel's own color."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, FloatParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class Fractalize(BaseEffect):
    name: str = "fractalize"
    label: str = "Fractalize"
    category: str = "Color & Tone"
    description: str = (
        "Treats each pixel's red/green as a point on the complex plane and iterates "
        "it through the Mandelbrot escape-time formula, recoloring by how fast it "
        "escaped and blending the result back over the original."
    )
    params: tuple = (
        IntParam(
            "iterations",
            "Iterations",
            5,
            60,
            20,
            intensity="none",
            help="How many escape-time steps to run — more reveals finer fractal detail, not more glitchiness.",
        ),
        FloatParam(
            "mix",
            "Mix",
            0.0,
            1.0,
            0.6,
            help="How much the fractal recoloring takes over from the original image — 0 is a no-op.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        mix = float(values["mix"])
        if mix <= 0.0:
            return img.copy()

        iterations = int(values["iterations"])
        h, w = img.shape[:2]

        re = (img[..., 0].astype(np.float64) / 255.0 - 0.5) * 4.0
        im = (img[..., 1].astype(np.float64) / 255.0 - 0.5) * 4.0
        c = re + 1j * im

        z = np.zeros_like(c)
        escaped = np.zeros((h, w), dtype=bool)
        iters = np.full((h, w), iterations, dtype=np.int32)

        for i in range(iterations):
            # Recompute the whole array and mask with np.where rather than
            # fancy-indexing z[active] — measurably faster (no gather/scatter
            # copy per iteration) for the same result.
            z = np.where(escaped, z, z * z + c)
            newly = (np.abs(z) > 2.0) & ~escaped
            iters[newly] = i
            escaped |= newly

        shade = (iters.astype(np.float64) / float(iterations) * 255.0).astype(np.uint8)
        fractal_rgb = np.repeat(shade[..., None], 3, axis=2)

        out = img.copy()
        rgb = img[..., :3].astype(np.float64)
        blended = rgb * (1.0 - mix) + fractal_rgb.astype(np.float64) * mix
        out[..., :3] = np.clip(blended, 0, 255).astype(np.uint8)
        return out
