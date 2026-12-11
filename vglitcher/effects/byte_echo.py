"""Byte echo — an audio-style delay with feedback applied to the pixel byte stream."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, EnumParam, FloatParam, IntParam
from vglitcher.registry import register_effect


@register_effect
class ByteEcho(BaseEffect):
    name: str = "byte_echo"
    label: str = "Byte Echo"
    category: str = "Corruption & Compression"
    description: str = (
        "Treats the RGB bytes as an audio signal and adds delayed, decaying echoes of it — the "
        "databending 'delay pedal'. Delay is in whole rows, plus an optional sideways skew."
    )
    params: tuple = (
        FloatParam(
            "delay",
            "Delay",
            0.005,
            0.5,
            0.04,
            step=0.005,
            intensity="none",
            help="Echo delay in whole rows, as a fraction of the image height — the same "
            "composition at any resolution.",
        ),
        FloatParam(
            "skew",
            "Skew",
            0.0,
            0.5,
            0.013,
            step=0.001,
            help="Extra delay as a fraction of the image width: makes the echoes slant sideways.",
        ),
        IntParam(
            "channel",
            "Channel offset",
            0,
            2,
            0,
            intensity="none",
            help="Delays the echo by 0-2 bytes, rotating which colour channel echoes into which.",
        ),
        IntParam("taps", "Echoes", 1, 8, 3, help="Number of repeated echoes."),
        FloatParam(
            "feedback",
            "Feedback",
            0.0,
            1.0,
            0.6,
            help="How loud each echo is relative to the previous one.",
        ),
        FloatParam(
            "jitter",
            "Jitter",
            0.0,
            0.5,
            0.1,
            help="Random variation of each echo's delay, as a fraction of the delay.",
        ),
        EnumParam(
            "mode",
            "Mode",
            ("blend", "wrap"),
            "blend",
            help="'blend' mixes echoes smoothly like ghosts; 'wrap' adds bytes with overflow, "
            "which gives harsh colour noise.",
        ),
        IntParam(
            "seed",
            "Seed",
            0,
            9999,
            0,
            intensity="none",
            help="Random seed — same seed and settings, same echo delays.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        rng = np.random.default_rng(int(values["seed"]))
        stream = img[..., :3].reshape(-1)
        n = stream.size
        g = float(values["feedback"])
        h, w = img.shape[:2]
        rows = float(values["delay"]) * h
        skew = int(round(float(values["skew"]) * w)) * 3 + int(values["channel"])
        jitter = float(values["jitter"])
        wrap = values["mode"] == "wrap"

        acc = stream.astype(np.int32 if wrap else np.float32)
        taps: list[tuple[int, float]] = []
        for k in range(1, int(values["taps"]) + 1):
            d = int(round(rows * k * (1.0 + rng.uniform(-jitter, jitter)))) * w * 3 + skew
            if 0 < d < n and g**k > 0:
                taps.append((d, g**k))
        for d, gain in taps:
            if wrap:
                acc[d:] += (stream[:-d] * np.float32(gain)).astype(np.int32)
            else:
                acc[d:] += stream[:-d] * np.float32(gain)
        if wrap:
            res = acc & 255
        else:
            # Normalise per segment: bytes before an echo starts have fewer echoes summed.
            starts = sorted({0, *(d for d, _ in taps)})
            ends = starts[1:] + [n]
            res = acc
            for a, b in zip(starts, ends):
                res[a:b] /= 1.0 + sum(gain for d, gain in taps if d <= a)
        out = img.copy()
        out[..., :3] = np.clip(res, 0, 255).astype(np.uint8).reshape(img[..., :3].shape)
        return out
