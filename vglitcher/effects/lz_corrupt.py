"""LZ Corrupt — simulates corrupted LZ77-style back-references.

Inspired by `lz77_images` (`tsulej/generateme`, Unlicense), which runs a real
hand-rolled LZ77 compressor — an O(n * window * lookahead) sequential search,
impractical in pure Python at real image resolutions. This skips the actual
compression step and directly simulates its failure mode: a "back-reference"
copying a span of bytes from the wrong offset, which is the visual signature
of a corrupted LZ77 stream.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, FloatParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class LzCorrupt(BaseEffect):
    name: str = "lz_corrupt"
    label: str = "LZ Corrupt"
    category: str = "Corruption & Compression"
    description: str = (
        "Simulates a corrupted LZ77 back-reference: repeatedly copies a span of bytes "
        "from a random earlier position in the flattened image data onto another, as if "
        "a compressed stream's offset/length pair had been scrambled."
    )
    params: tuple = (
        IntParam(
            "events",
            "Corruption events",
            0,
            300,
            40,
            help="How many bad back-references to simulate — more means more scrambled.",
        ),
        FloatParam(
            "max_span",
            "Max span (% of data)",
            0.0,
            0.2,
            0.02,
            step=0.005,
            help=(
                "Longest byte span a single corrupted back-reference can copy, as a fraction "
                "of the whole image's data — a fixed byte count would look dramatic on a small "
                "preview and vanish on a full-resolution photo, so this scales with image size."
            ),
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
        events = int(values["events"])
        max_span_fraction = float(values["max_span"])
        if events <= 0 or max_span_fraction <= 0.0:
            return img.copy()

        rng = np.random.default_rng(int(values["seed"]))
        h, w = img.shape[:2]
        flat = img[..., :3].reshape(-1).copy()
        n = flat.shape[0]
        max_span = max(4, int(max_span_fraction * n))

        for _ in range(events):
            span = int(rng.integers(4, max_span + 1))
            if span >= n:
                continue
            dst = int(rng.integers(0, n - span))
            src = int(rng.integers(0, n - span))
            flat[dst : dst + span] = flat[src : src + span]

        out = img.copy()
        out[..., :3] = flat.reshape(h, w, 3)
        return out
