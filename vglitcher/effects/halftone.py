"""Halftone — CMYK dots on rotated screens, printed on white paper."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from vglitcher.base import BaseEffect, FloatParam, IntParam
from vglitcher.registry import register_effect

# Classic screen angles for C, M, Y, K.
_ANGLES = (15.0, 75.0, 0.0, 45.0)
_STRIP = 256


def _cmyk(rgb: np.ndarray) -> np.ndarray:
    """(h, w, 3) float 0-1 -> (4, h, w) CMYK coverage."""
    k = 1.0 - rgb.max(axis=-1)
    d = np.maximum(1.0 - k, 1e-4)
    c, m, y = ((1.0 - rgb[..., i] - k) / d for i in range(3))
    return np.stack([c, m, y, k])


def _dots(cov: np.ndarray, y0: int, width: int, cell: float, angle: float, gain: float) -> np.ndarray:
    """Anti-aliased dot mask for one ink on a rotated grid, for rows starting at y0."""
    h = cov.shape[0]
    th = np.deg2rad(angle)
    ys, xs = np.mgrid[y0 : y0 + h, 0:width].astype(np.float32)
    u = (xs * np.cos(th) + ys * np.sin(th)) / cell
    v = (-xs * np.sin(th) + ys * np.cos(th)) / cell
    du = u - np.floor(u) - 0.5
    dv = v - np.floor(v) - 0.5
    dist = np.sqrt(du * du + dv * dv)
    radius = np.sqrt(np.clip(cov, 0, 1)) * 0.7071 * gain
    ink = np.clip((radius - dist) * cell + 0.5, 0.0, 1.0)
    # Anti-aliasing would leave a faint dot even at zero coverage: fade it out.
    return ink * np.clip(cov * 30.0, 0.0, 1.0)


@register_effect
class Halftone(BaseEffect):
    name: str = "halftone"
    label: str = "Halftone"
    category: str = "Generative & Painterly"
    description: str = (
        "Redraws the image as printed CMYK halftone dots on rotated screens, like a comic or "
        "newspaper print."
    )
    params: tuple = (
        FloatParam(
            "cell",
            "Cell size",
            0.004,
            0.06,
            0.012,
            step=0.002,
            help="Dot grid spacing as a fraction of the image width, so the look is the same at "
            "any resolution. Larger cells = coarser, more graphic dots.",
        ),
        FloatParam(
            "dot_gain",
            "Dot gain",
            0.5,
            1.6,
            1.0,
            step=0.05,
            intensity="none",
            help="Scales the dots: above 1 they merge and darken, below 1 they shrink.",
        ),
        IntParam(
            "angle",
            "Screen angle",
            0,
            89,
            0,
            intensity="none",
            help="Rotates all four screens together, in degrees.",
        ),
        FloatParam(
            "mix",
            "Mix",
            0.0,
            1.0,
            1.0,
            help="Blend between the original image (0) and the halftone print (1).",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        h, w = img.shape[:2]
        cell = max(2.0, float(values["cell"]) * w)
        gain = float(values["dot_gain"])
        base_angle = float(values["angle"])
        mix = float(values["mix"])

        # Smooth coverage at cell scale so each dot sees the local average ink.
        soft = Image.fromarray(img[..., :3], "RGB").filter(ImageFilter.GaussianBlur(cell * 0.5))
        soft = np.asarray(soft)

        out = img.copy()
        for y0 in range(0, h, _STRIP):
            y1 = min(h, y0 + _STRIP)
            cov = _cmyk(soft[y0:y1].astype(np.float32) / 255.0)
            paper = np.ones((y1 - y0, w, 3), dtype=np.float32)
            keys = 1.0 - _dots(cov[3], y0, w, cell, _ANGLES[3] + base_angle, gain)
            for i in range(3):
                ink = _dots(cov[i], y0, w, cell, _ANGLES[i] + base_angle, gain)
                paper[..., i] = (1.0 - ink) * keys
            orig = img[y0:y1, :, :3].astype(np.float32)
            out[y0:y1, :, :3] = np.clip(orig + (paper * 255.0 - orig) * mix, 0, 255).astype(np.uint8)
        return out
