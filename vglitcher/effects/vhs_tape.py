"""VHS Tape — luma/chroma split with chroma bandwidth loss and sync jitter.

Inspired by `ntsc_analogtv`/`composite_video_simulator` from `tsulej/generateme`
(Unlicense) — neither is a practical port (the first's actual signal-processing
code lives in a compiled `.jar` with no source in the repo; the second has full
source but is a ~15-stage pipeline built on per-row IIR filters that would need
a new `scipy` dependency to vectorize). This reimplements the two qualities
that read as "authentic analog video damage" without either: NTSC's much
lower chroma bandwidth (blurred color, sharp luma) and horizontal sync jitter
(per-row desync), both numpy-only.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, FloatParam, IntParam
from vglitcher.registry import register_effect

_LUMA_WEIGHTS = (0.299, 0.587, 0.114)


def _box_blur_horizontal(arr: np.ndarray, width: int) -> np.ndarray:
    """Vectorized horizontal box blur via a cumulative sum — whole array at
    once, no per-row loop. `arr` is (H, W, C) float32, edge-padded."""
    width = max(1, width)
    if width == 1:
        return arr
    h, w, c = arr.shape
    left = width // 2
    right = width - 1 - left
    padded = np.pad(arr, ((0, 0), (left, right), (0, 0)), mode="edge")
    csum = np.cumsum(padded, axis=1)
    csum = np.concatenate([np.zeros((h, 1, c), dtype=csum.dtype), csum], axis=1)
    return (csum[:, width:, :] - csum[:, :-width, :]) / float(width)


@register_effect
class VhsTape(BaseEffect):
    name: str = "vhs_tape"
    label: str = "VHS Tape"
    category: str = "Analog & Broadcast"
    description: str = (
        "Splits the image into luma and chroma, blurs only the chroma horizontally "
        "(NTSC's much lower color bandwidth) and adds per-row horizontal sync jitter "
        "plus chroma noise — the look of a well-worn analog video tape."
    )
    params: tuple = (
        IntParam(
            "chroma_blur",
            "Chroma blur (px)",
            1,
            61,
            15,
            step=2,
            help="Horizontal blur width applied only to the color (not brightness) — higher smears color further.",
        ),
        IntParam(
            "jitter",
            "Sync jitter (px)",
            0,
            30,
            4,
            help="Maximum random horizontal desync per scanline.",
        ),
        FloatParam(
            "chroma_noise",
            "Chroma noise",
            0.0,
            40.0,
            6.0,
            help="Random noise added only to the color channels, like tape static.",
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
        chroma_blur = int(values["chroma_blur"])
        jitter = int(values["jitter"])
        chroma_noise = float(values["chroma_noise"])
        rng = np.random.default_rng(int(values["seed"]))

        rgb = img[..., :3].astype(np.float32)
        luma = sum(w * rgb[..., i] for i, w in enumerate(_LUMA_WEIGHTS))
        chroma = rgb - luma[..., None]

        chroma = _box_blur_horizontal(chroma, chroma_blur)
        if chroma_noise > 0.0:
            chroma = chroma + rng.normal(0.0, chroma_noise, size=chroma.shape)

        combined = luma[..., None] + chroma

        if jitter > 0:
            h = combined.shape[0]
            offsets = rng.integers(-jitter, jitter + 1, size=h)
            jittered = np.empty_like(combined)
            for y in range(h):
                jittered[y] = np.roll(combined[y], int(offsets[y]), axis=0)
            combined = jittered

        out = img.copy()
        out[..., :3] = np.clip(combined, 0, 255).astype(np.uint8)
        return out
