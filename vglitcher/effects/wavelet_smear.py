"""Wavelet Smear — Haar wavelet coefficient thresholding for multi-scale smear artifacts."""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, FloatParam
from vglitcher.registry import register_effect


def _forward_haar(a: np.ndarray) -> np.ndarray:
    """In-place-style forward Haar transform along axis=1. `a` is float64, width a power of 2."""
    length = a.shape[1]
    while length > 1:
        half = length // 2
        evens = a[:, 0:length:2].copy()
        odds = a[:, 1:length:2].copy()
        a[:, 0:half] = (evens + odds) / 2
        a[:, half:length] = (evens - odds) / 2
        length = half
    return a


def _inverse_haar(a: np.ndarray) -> np.ndarray:
    """Exact inverse of `_forward_haar`."""
    width = a.shape[1]
    length = 2
    while length <= width:
        half = length // 2
        s = a[:, 0:half].copy()
        d = a[:, half:length].copy()
        a[:, 0:length:2] = s + d
        a[:, 1:length:2] = s - d
        length *= 2
    return a


@register_effect
class WaveletSmear(BaseEffect):
    name: str = "wavelet_smear"
    label: str = "Wavelet Smear"
    category: str = "Corruption & Compression"
    description: str = (
        "A vectorized Haar wavelet transform per row: detail coefficients below a threshold are "
        "zeroed before the inverse transform, smearing the image into blocky multi-scale bands — "
        "distinct from JPEG Decay, which is DCT/JPEG-based rather than wavelet-based."
    )
    params: tuple = (
        FloatParam(
            "threshold",
            "Threshold",
            0.0,
            40.0,
            14.0,
            step=0.5,
            help="Detail coefficients below this magnitude are zeroed; higher values smear more scales together.",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        threshold = float(values["threshold"])
        h, w = img.shape[:2]

        padded_w = 1
        while padded_w < w:
            padded_w *= 2
        pad = padded_w - w

        rgb = img[..., :3].astype(np.float64)
        if pad:
            rgb = np.pad(rgb, ((0, 0), (0, pad), (0, 0)), mode="edge")

        out_channels = []
        for c in range(3):
            coeffs = _forward_haar(rgb[:, :, c].copy())
            if threshold > 0.0:
                # The single running-average column (index 0) is never thresholded —
                # only detail coefficients (everything else) are.
                detail = coeffs[:, 1:]
                detail[np.abs(detail) < threshold] = 0.0
            recon = _inverse_haar(coeffs)
            out_channels.append(recon[:, :w])

        out = img.copy()
        out[..., :3] = np.clip(np.stack(out_channels, axis=-1), 0, 255).astype(np.uint8)
        return out
