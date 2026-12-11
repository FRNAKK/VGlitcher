"""Bit XOR — databend-style XOR of pixel bytes with a constant."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, BoolParam, FloatParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class BitXor(BaseEffect):
    name: str = "bit_xor"
    label: str = "Bit XOR"
    category: str = "Corruption & Compression"
    description: str = (
        "Databend-style XOR of pixel bytes against a constant value — the classic bit-flip glitch."
    )
    params: tuple = (
        IntParam(
            "value",
            "XOR value",
            0,
            255,
            64,
            help="Byte XORed against each affected channel; higher values scramble more of the tonal range.",
        ),
        FloatParam(
            "amount",
            "Amount",
            0.0,
            1.0,
            1.0,
            step=0.05,
            help="Blend between the original (0) and the fully XORed result (1), instead of all-or-nothing.",
        ),
        BoolParam("red", "Affect R", True, help="Apply the XOR to the red channel."),
        BoolParam("green", "Affect G", True, help="Apply the XOR to the green channel."),
        BoolParam("blue", "Affect B", True, help="Apply the XOR to the blue channel."),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        v = np.uint8(int(values["value"]) & 0xFF)
        amount = float(values["amount"])
        out = img.copy()
        if values["red"]:
            out[..., 0] = img[..., 0] ^ v
        if values["green"]:
            out[..., 1] = img[..., 1] ^ v
        if values["blue"]:
            out[..., 2] = img[..., 2] ^ v
        if amount >= 1.0:
            return out
        blended = img[..., :3].astype(np.float32) * (1 - amount) + out[..., :3].astype(np.float32) * amount
        out[..., :3] = np.clip(blended, 0, 255).astype(np.uint8)
        return out
