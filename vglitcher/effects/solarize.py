"""Solarize — inverts pixel values above a brightness threshold, the classic
darkroom re-exposure effect.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, BoolParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class Solarize(BaseEffect):
    name: str = "solarize"
    label: str = "Solarize"
    category: str = "Color & Tone"
    description: str = (
        "Inverts pixel values above a brightness threshold, a classic darkroom solarization effect."
    )
    params: tuple = (
        IntParam(
            "threshold",
            "Threshold",
            0,
            255,
            128,
            intensity="inverted",
            help="Brightness above which pixels get inverted — lower thresholds invert more of "
            "the image.",
        ),
        BoolParam(
            "per_channel",
            "Per-channel",
            False,
            help="Apply the threshold to each RGB channel independently instead of overall brightness.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        threshold = int(values["threshold"])
        per_channel = bool(values["per_channel"])

        out = img.copy()
        rgb = out[..., :3]
        inverted = 255 - rgb

        if per_channel:
            mask = rgb > threshold
        else:
            luma = (
                0.299 * rgb[..., 0].astype(np.float32)
                + 0.587 * rgb[..., 1].astype(np.float32)
                + 0.114 * rgb[..., 2].astype(np.float32)
            )
            mask = np.repeat((luma > threshold)[..., None], 3, axis=2)

        out[..., :3] = np.where(mask, inverted, rgb)
        return out
