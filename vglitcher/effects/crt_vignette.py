"""CRT vignette — darkened corners with a soft radial falloff, like an old
CRT monitor or television.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, FloatParam
from vglitcher.registry import register_effect


@register_effect
class CRTVignette(BaseEffect):
    name: str = "crt_vignette"
    label: str = "CRT Vignette"
    category: str = "Analog & Broadcast"
    description: str = (
        "Darkens the corners with a soft radial falloff, like an old CRT screen."
    )
    params: tuple = (
        FloatParam(
            "strength", "Strength", 0.0, 1.0, 0.6, step=0.05, help="How strong the corner darkening is."
        ),
        FloatParam(
            "radius",
            "Radius",
            0.3,
            1.5,
            1.0,
            step=0.05,
            intensity="inverted",
            help="How far the bright center extends before darkening begins — smaller values "
            "darken more of the image.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        strength = float(values["strength"])
        radius = max(float(values["radius"]), 1e-3)
        h, w = img.shape[:2]

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        ny = (yy - cy) / (h / 2.0)
        nx = (xx - cx) / (w / 2.0)
        dist = np.sqrt(nx**2 + ny**2)
        falloff = np.clip(dist / radius, 0.0, 1.0) ** 2
        mult = 1.0 - strength * falloff

        out = img.astype(np.float32)
        out[..., :3] *= mult[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)
