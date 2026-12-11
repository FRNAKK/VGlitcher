"""Pix2Line — flatten each row into runs bounded by a channel edge detector.

Ported from Tomasz Sulej's pix2line.pde (github.com/tsulej/generateme): scans
each row left to right on a chosen channel, starts a new run wherever the
channel jumps past ``tolerance`` since the run's start, and paints the whole
run with the color of the pixel where it started. The original also snapped
run boundaries to a Perlin-noise grid for a jagged edge; that decorative step
is dropped here to keep this a plain, fast, vectorizable run-length effect.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from vglitcher.base import BaseEffect, EnumParam, IntParam
from vglitcher.registry import register_effect

_RGB_CHANNELS = {"red": 0, "green": 1, "blue": 2}
_HSV_CHANNELS = {"hue": 0, "saturation": 1, "brightness": 2}


def _channel_values(rgb: np.ndarray, channel: str) -> np.ndarray:
    if channel in _RGB_CHANNELS:
        return rgb[..., _RGB_CHANNELS[channel]].astype(np.int16)
    hsv = np.asarray(Image.fromarray(rgb, "RGB").convert("HSV"))
    return hsv[..., _HSV_CHANNELS[channel]].astype(np.int16)


@register_effect
class Pix2Line(BaseEffect):
    name: str = "pix2line"
    label: str = "Pix2Line"
    category: str = "Generative & Painterly"
    description: str = (
        "Traces each row into flat-colored line segments, starting a new segment wherever the "
        "chosen channel jumps beyond tolerance since the segment's start pixel."
    )
    params: tuple = (
        EnumParam(
            "channel",
            "Channel",
            ("brightness", "hue", "saturation", "red", "green", "blue"),
            "brightness",
            help="Which channel drives the edge detection between segments.",
        ),
        IntParam(
            "tolerance",
            "Tolerance",
            1,
            255,
            50,
            intensity="inverted",
            help="How far the channel must drift from a segment's start before a new segment "
            "begins — higher tolerance makes fewer, longer, smoother segments.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        channel = values["channel"]
        tolerance = int(values["tolerance"])
        rgb = img[..., :3]
        h, w = rgb.shape[:2]
        if w == 0:
            return img.copy()

        chan = _channel_values(rgb, channel)

        change = np.zeros((h, w), dtype=bool)
        change[:, 0] = True
        current = chan[:, 0].copy()
        for x in range(1, w):
            col = chan[:, x]
            trigger = np.abs(current - col) >= tolerance
            change[:, x] = trigger
            current = np.where(trigger, col, current)

        start_idx = np.where(change, np.arange(w)[None, :], -1)
        start_idx = np.maximum.accumulate(start_idx, axis=1)
        rows = np.arange(h)[:, None]

        out = img.copy()
        out[..., :3] = rgb[rows, start_idx]
        return out
