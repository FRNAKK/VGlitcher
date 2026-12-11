"""Scanlines — CRT-style periodic dark lines."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, EnumParam, FloatParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class Scanlines(BaseEffect):
    name: str = "scanlines"
    label: str = "Scanlines"
    category: str = "Analog & Broadcast"
    description: str = "CRT-style periodic dark lines overlaid across the image."
    params: tuple = (
        IntParam(
            "period",
            "Period (px)",
            2,
            20,
            3,
            intensity="inverted",
            help="Spacing in pixels between scanlines — smaller values pack lines tighter.",
        ),
        FloatParam(
            "strength",
            "Strength",
            0.0,
            1.0,
            0.5,
            0.05,
            help="How dark the scanlines are, from none to fully black.",
        ),
        EnumParam(
            "orientation",
            "Orientation",
            ("horizontal", "vertical"),
            "horizontal",
            help="Draw scanlines horizontally or vertically.",
        ),
        EnumParam(
            "tint",
            "Tint",
            ("none", "green", "amber", "blue"),
            "none",
            help="Phosphor color the scanlines darken towards, instead of plain black — like an old CRT.",
        ),
    )

    _TINTS = {
        "green": (0.2, 1.0, 0.2),
        "amber": (1.0, 0.6, 0.1),
        "blue": (0.3, 0.6, 1.0),
    }

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        period = max(2, int(values["period"]))
        strength = float(values["strength"])
        tint = values["tint"]
        out = img.astype(np.float32)
        h, w = img.shape[:2]
        if values["orientation"] == "horizontal":
            idx = np.arange(h) % period == 0
        else:
            idx = np.arange(w) % period == 0

        if tint == "none":
            factor = np.array([1.0 - strength] * 3, dtype=np.float32)
        else:
            # Darken towards the tint color instead of towards black.
            factor = 1.0 - strength * (1.0 - np.array(self._TINTS[tint], dtype=np.float32))

        if values["orientation"] == "horizontal":
            out[idx, :, :3] *= factor
        else:
            out[:, idx, :3] *= factor
        return np.clip(out, 0, 255).astype(np.uint8)
