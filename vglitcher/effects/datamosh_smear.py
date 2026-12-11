"""Datamosh smear — drags bands of the image in one direction, mimicking a
dropped video keyframe where motion vectors keep copying stale data.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, EnumParam, FloatParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class DatamoshSmear(BaseEffect):
    name: str = "datamosh_smear"
    label: str = "Datamosh Smear"
    category: str = "Corruption & Compression"
    description: str = "Smears bands of the image in one direction, mimicking dropped video keyframes."
    params: tuple = (
        IntParam(
            "band_height",
            "Band size (px)",
            2,
            100,
            12,
            intensity="inverted",
            help="Height (or width) of each candidate band — smaller bands create more, choppier smears.",
        ),
        IntParam(
            "smear_length",
            "Smear length (px)",
            1,
            300,
            40,
            help="How far each smeared band's content gets dragged.",
        ),
        FloatParam(
            "probability",
            "Band probability",
            0.0,
            1.0,
            0.4,
            step=0.05,
            help="Chance each band gets smeared at all — higher affects more of the image.",
        ),
        EnumParam(
            "direction",
            "Direction",
            ("horizontal", "vertical"),
            "vertical",
            help="Drag bands downward (vertical) or sideways (horizontal).",
        ),
        IntParam(
            "seed",
            "Seed",
            0,
            999_999,
            0,
            intensity="none",
            help="Random seed for which bands get smeared — same seed reproduces the same result.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        band = max(1, int(values["band_height"]))
        smear_length = max(1, int(values["smear_length"]))
        probability = float(values["probability"])
        rng = np.random.default_rng(int(values["seed"]))

        out = img.copy()
        if values["direction"] == "vertical":
            h = img.shape[0]
            y = 0
            while y < h:
                band_end = min(y + band, h)
                if rng.random() < probability:
                    source_row = out[y : y + 1]
                    extend_end = min(y + smear_length, h)
                    out[y:extend_end] = np.broadcast_to(source_row, (extend_end - y, *source_row.shape[1:]))
                y = band_end
        else:
            w = img.shape[1]
            x = 0
            while x < w:
                band_end = min(x + band, w)
                if rng.random() < probability:
                    source_col = out[:, x : x + 1]
                    extend_end = min(x + smear_length, w)
                    out[:, x:extend_end] = np.broadcast_to(
                        source_col, (out.shape[0], extend_end - x, source_col.shape[2])
                    )
                x = band_end
        return out
