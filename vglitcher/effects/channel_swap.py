"""Channel swap — permute RGB planes."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, EnumParam, FloatParam
from vglitcher.registry import register_effect

_ORDERS = {
    "RGB": (0, 1, 2),
    "RBG": (0, 2, 1),
    "GRB": (1, 0, 2),
    "GBR": (1, 2, 0),
    "BRG": (2, 0, 1),
    "BGR": (2, 1, 0),
}


@register_effect
class ChannelSwap(BaseEffect):
    name: str = "channel_swap"
    label: str = "Channel Swap"
    category: str = "Color & Tone"
    description: str = "Permutes the R, G, B planes into a different channel order."
    params: tuple = (
        EnumParam(
            "order",
            "Order",
            tuple(_ORDERS),
            "BGR",
            help="Channel order to remap the image into, e.g. BGR swaps red and blue.",
        ),
        FloatParam(
            "mix",
            "Mix",
            0.0,
            1.0,
            1.0,
            step=0.05,
            help="Blend between the original image (0) and the fully swapped result (1).",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        order = _ORDERS[values["order"]]
        mix = float(values["mix"])
        swapped = img.copy()
        swapped[..., 0] = img[..., order[0]]
        swapped[..., 1] = img[..., order[1]]
        swapped[..., 2] = img[..., order[2]]
        if mix >= 1.0:
            return swapped
        out = img.copy()
        blended = img[..., :3].astype(np.float32) * (1 - mix) + swapped[..., :3].astype(np.float32) * mix
        out[..., :3] = np.clip(blended, 0, 255).astype(np.uint8)
        return out
