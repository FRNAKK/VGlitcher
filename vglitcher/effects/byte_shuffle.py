"""Byte Shuffle — shuffles fixed-size chunks of the flat RGB byte stream."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, FloatParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class ByteShuffle(BaseEffect):
    name: str = "byte_shuffle"
    label: str = "Byte Shuffle"
    category: str = "Corruption & Compression"
    description: str = (
        "Splits the flattened RGB byte stream into fixed-size chunks and shuffles a fraction of "
        "them. Operating on the flat stream rather than 2D blocks makes the resulting glitches "
        "cut diagonally across scanlines, unlike Block Echo or Mosaic."
    )
    params: tuple = (
        IntParam(
            "chunk_size",
            "Chunk size (bytes)",
            2,
            4096,
            64,
            intensity="inverted",
            help="Bytes per shuffled chunk; smaller chunks look more chaotic, bigger chunks stay calmer/more coherent.",
        ),
        FloatParam(
            "amount",
            "Amount",
            0.0,
            1.0,
            0.15,
            step=0.05,
            help="Fraction of chunks that get shuffled among themselves.",
        ),
        IntParam(
            "seed",
            "Seed",
            0,
            9999,
            0,
            intensity="none",
            help="Random seed — same seed and settings always reproduce the same result.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        amount = float(values["amount"])
        chunk_size = int(values["chunk_size"])
        h, w = img.shape[:2]

        flat = img[..., :3].reshape(-1).copy()
        n = flat.shape[0]

        if amount <= 0.0:
            out = img.copy()
            out[..., :3] = flat.reshape(h, w, 3)
            return out

        num_chunks = -(-n // chunk_size)  # ceil div
        pad = num_chunks * chunk_size - n
        if pad:
            flat = np.pad(flat, (0, pad))
        chunks = flat.reshape(num_chunks, chunk_size)

        rng = np.random.default_rng(int(values["seed"]))
        num_to_shuffle = round(amount * num_chunks)
        if num_to_shuffle >= 2:
            idx = rng.choice(num_chunks, size=num_to_shuffle, replace=False)
            shuffled = rng.permutation(idx)
            chunks[idx] = chunks[shuffled]

        flat = chunks.reshape(-1)[:n]
        out = img.copy()
        out[..., :3] = flat.reshape(h, w, 3)
        return out
