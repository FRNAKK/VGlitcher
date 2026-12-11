"""Levels — the classic black point / white point / gamma tonal remap.

Not a glitch: a finishing control, so a piece can be balanced here instead of
round-tripping through another editor.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, EnumParam, FloatParam, IntParam
from vglitcher.registry import register_effect

CHANNELS = ("rgb", "r", "g", "b")


@register_effect
class Levels(BaseEffect):
    name: str = "levels"
    label: str = "Levels"
    category: str = "Color & Tone"
    description: str = (
        "Remaps tones between a black point and a white point, with a gamma curve in between — "
        "the standard contrast/exposure control, per channel if you want a color cast."
    )
    params: tuple = (
        IntParam(
            "in_black",
            "Input black",
            0,
            254,
            0,
            intensity="none",
            help="Input level that becomes pure black — raise it to deepen shadows.",
        ),
        IntParam(
            "in_white",
            "Input white",
            1,
            255,
            255,
            intensity="none",
            help="Input level that becomes pure white — lower it to blow out highlights.",
        ),
        FloatParam(
            "gamma",
            "Gamma",
            0.1,
            4.0,
            1.0,
            step=0.05,
            intensity="none",
            help="Midtone curve — below 1 darkens, above 1 brightens. 1.0 is linear.",
        ),
        IntParam(
            "out_black",
            "Output black",
            0,
            255,
            0,
            intensity="none",
            help="Darkest value the result is allowed to reach — raise it to wash out blacks.",
        ),
        IntParam(
            "out_white",
            "Output white",
            0,
            255,
            255,
            intensity="none",
            help="Brightest value the result is allowed to reach — lower it to mute highlights.",
        ),
        EnumParam(
            "channel",
            "Channel",
            CHANNELS,
            "rgb",
            help="Apply to all three channels together, or to one channel for a color shift.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        in_black = int(values["in_black"])
        in_white = max(int(values["in_white"]), in_black + 1)
        gamma = max(float(values["gamma"]), 1e-3)
        out_black = int(values["out_black"])
        out_white = int(values["out_white"])
        channel = values["channel"]
        if channel not in CHANNELS:
            raise ValueError(f"unknown channel {channel!r}")

        # A 256-entry lookup table: the whole remap costs one uint8 index,
        # whatever the image size.
        ramp = np.arange(256, dtype=np.float32)
        normalized = np.clip((ramp - in_black) / (in_white - in_black), 0.0, 1.0)
        curved = normalized ** (1.0 / gamma)
        lut = np.clip(out_black + curved * (out_white - out_black) + 0.5, 0, 255).astype(np.uint8)

        out = img.copy()
        if channel == "rgb":
            out[..., :3] = lut[out[..., :3]]
        else:
            index = CHANNELS.index(channel) - 1
            out[..., index] = lut[out[..., index]]
        return out
