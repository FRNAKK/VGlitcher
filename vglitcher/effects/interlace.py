"""Interlace — offset even/odd fields and drop fields like a bad video capture."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, FloatParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class Interlace(BaseEffect):
    name: str = "interlace"
    label: str = "Interlace"
    category: str = "Analog & Broadcast"
    description: str = (
        "Shifts even and odd scanlines sideways (combing) and randomly drops one field in bands, "
        "doubling lines like a broken interlaced video signal."
    )
    params: tuple = (
        FloatParam(
            "offset",
            "Field offset",
            0.0,
            0.06,
            0.012,
            step=0.002,
            help="Sideways shift between even and odd fields, as a fraction of the image width.",
        ),
        FloatParam(
            "field_drop",
            "Field drop",
            0.0,
            1.0,
            0.35,
            help="Fraction of horizontal bands where the odd field is replaced by its even "
            "neighbour (line doubling).",
        ),
        FloatParam(
            "band",
            "Band height",
            0.01,
            0.3,
            0.06,
            step=0.01,
            intensity="inverted",
            help="Height of each field-drop band as a fraction of the image height.",
        ),
        IntParam(
            "seed",
            "Seed",
            0,
            9999,
            0,
            intensity="none",
            help="Random seed — same seed and settings, same dropped bands.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        h, w = img.shape[:2]
        rng = np.random.default_rng(int(values["seed"]))
        shift = int(round(float(values["offset"]) * w))
        out = img.copy()
        if shift:
            out[0::2, :, :3] = np.roll(img[0::2, :, :3], shift, axis=1)
            out[1::2, :, :3] = np.roll(img[1::2, :, :3], -shift, axis=1)

        band = max(2, int(round(float(values["band"]) * h)))
        n_bands = -(-h // band)
        dropped = rng.random(n_bands) < float(values["field_drop"])
        rows = np.arange(h)
        drop_rows = dropped[rows // band] & (rows % 2 == 1)
        src = np.where(drop_rows, rows - 1, rows)
        out[..., :3] = out[src][..., :3]
        return out
