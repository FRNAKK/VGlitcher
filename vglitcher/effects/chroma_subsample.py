"""Chroma subsample — blocky colour smear like an over-compressed 4:2:0 / 4:1:1 video."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, EnumParam, FloatParam, IntParam
from vglitcher.registry import register_effect

_SHAPES = {"4:2:0": (1.0, 1.0), "4:1:1": (4.0, 1.0), "4:4:0": (1.0, 2.0)}


def _blocks(plane: np.ndarray, bh: int, bw: int) -> np.ndarray:
    """Average ``plane`` over (bh, bw) blocks and blow it back up to full size."""
    h, w = plane.shape
    ph, pw = -h % bh, -w % bw
    p = np.pad(plane, ((0, ph), (0, pw)), mode="edge")
    small = p.reshape(p.shape[0] // bh, bh, p.shape[1] // bw, bw).mean(axis=(1, 3))
    return np.repeat(np.repeat(small, bh, axis=0), bw, axis=1)[:h, :w]


@register_effect
class ChromaSubsample(BaseEffect):
    name: str = "chroma_subsample"
    label: str = "Chroma Subsample"
    category: str = "Corruption & Compression"
    description: str = (
        "Keeps the brightness sharp but averages colour over big blocks (4:2:0, 4:1:1, 4:4:0) "
        "and can slide the colour planes, so colours bleed out of the lines like bad video."
    )
    params: tuple = (
        FloatParam(
            "block",
            "Block size",
            0.002,
            0.1,
            0.03,
            step=0.002,
            help="Colour block size as a fraction of the image width — larger blocks, blockier "
            "colour.",
        ),
        EnumParam(
            "mode",
            "Subsampling",
            tuple(_SHAPES),
            "4:2:0",
            help="Block shape: square (4:2:0), four times wider (4:1:1) or twice taller (4:4:0).",
        ),
        FloatParam(
            "saturation",
            "Saturation",
            0.5,
            3.0,
            1.6,
            step=0.05,
            intensity="none",
            help="Colour boost applied to the subsampled chroma to make the bleed visible.",
        ),
        FloatParam(
            "smear",
            "Smear",
            0.0,
            0.2,
            0.03,
            step=0.005,
            help="Random sideways slide of the colour in each row of blocks, as a fraction of "
            "the image width.",
        ),
        IntParam(
            "seed",
            "Seed",
            0,
            9999,
            0,
            intensity="none",
            help="Random seed — same seed and settings, same colour slides.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        h, w = img.shape[:2]
        rng = np.random.default_rng(int(values["seed"]))
        mx, my = _SHAPES[str(values["mode"])]
        bw = max(1, int(round(float(values["block"]) * w * mx)))
        bh = max(1, int(round(float(values["block"]) * w * my)))

        r, g, b = (img[..., i].astype(np.float32) for i in range(3))
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = _blocks((b - y) * 0.564, bh, bw)
        cr = _blocks((r - y) * 0.713, bh, bw)

        max_shift = int(round(float(values["smear"]) * w))
        if max_shift:
            shifts = rng.integers(-max_shift, max_shift + 1, size=-(-h // bh))[np.arange(h) // bh]
            cols = (np.arange(w)[None, :] - shifts[:, None]) % w
            cb = np.take_along_axis(cb, cols, axis=1)
            cr = np.take_along_axis(cr, cols, axis=1)

        sat = float(values["saturation"])
        r2 = y + cr * sat / 0.713
        b2 = y + cb * sat / 0.564
        g2 = (y - 0.299 * r2 - 0.114 * b2) / 0.587
        out = img.copy()
        for i, plane in enumerate((r2, g2, b2)):
            out[..., i] = np.clip(plane, 0, 255).astype(np.uint8)
        return out
