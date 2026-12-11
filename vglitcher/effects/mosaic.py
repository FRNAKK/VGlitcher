"""Mosaic — downscale into blocky cells and scale back up (pixelation)."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, IntParam
from vglitcher.registry import register_effect


@register_effect
class Mosaic(BaseEffect):
    name: str = "mosaic"
    label: str = "Mosaic"
    category: str = "Geometric & Optical"
    description: str = (
        "Downscales the image into blocky cells and scales it back up, the classic "
        "low-res pixelation glitch."
    )
    params: tuple = (
        IntParam(
            "block_size",
            "Block size (px)",
            2,
            100,
            12,
            help="Size of each mosaic cell — bigger blocks mean chunkier pixelation.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        block = max(1, int(values["block_size"]))
        h, w = img.shape[:2]
        rgb = img[..., :3].astype(np.float32)

        pad_h = (-h) % block
        pad_w = (-w) % block
        padded = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        ph, pw = padded.shape[:2]
        ny, nx = ph // block, pw // block

        blocks = padded.reshape(ny, block, nx, block, 3)
        block_means = blocks.mean(axis=(1, 3))

        mosaic = np.repeat(np.repeat(block_means, block, axis=0), block, axis=1)
        mosaic = mosaic[:h, :w]

        out = img.copy()
        out[..., :3] = np.clip(mosaic, 0, 255).astype(np.uint8)
        return out
