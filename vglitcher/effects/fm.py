"""FM — modulate/demodulate each row's channel signal against a carrier wave.

Ported from old/fm_1.pde: treats each image row as a signal, phase-modulates
it onto a cosine carrier, then demodulates and low-pass filters the result.
The original sketch drove carrier/bandwidth from the mouse position and could
switch colorspace; here they're plain parameters and the colorspace is
always RGB (the sketch's own default, ``first_channel_only = false``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, BoolParam, FloatParam, IntParam
from vglitcher.registry import register_effect

# Cascaded low-pass filter cutoffs, as fractions of a fixed sample rate — the
# original sketch's own comment says "better don't touch it", so they're kept
# as constants rather than exposed parameters.
_RATE = 100_000.0
_CUTOFFS = (0.25 * _RATE, 0.1 * _RATE, 0.05 * _RATE)


def _alpha(cutoff_hz: float) -> float:
    tau = 1.0 / (cutoff_hz * 2 * np.pi)
    dt = 1.0 / _RATE
    return dt / (tau + dt)


def _remap(v: np.ndarray, in_min: float, in_max: float, out_min: float, out_max: float) -> np.ndarray:
    span = in_max - in_min
    if span == 0:
        return np.full_like(np.asarray(v, dtype=np.float64), out_min)
    return out_min + (v - in_min) * (out_max - out_min) / span


@register_effect
class FM(BaseEffect):
    name: str = "fm"
    label: str = "FM"
    category: str = "Generative & Painterly"
    description: str = (
        "Phase-modulates each row's channel values onto a cosine carrier, then demodulates "
        "and low-pass filters the result — a frequency-modulation glitch ported from a "
        "Processing sketch."
    )
    params: tuple = (
        FloatParam(
            "carrier",
            "Carrier",
            0.0,
            1.0,
            0.5,
            step=0.01,
            help="Carrier wave frequency — higher packs tighter FM bands across each row.",
        ),
        FloatParam(
            "bandwidth",
            "Bandwidth",
            0.0,
            1.0,
            0.5,
            step=0.01,
            help="Modulation bandwidth — higher pushes the demodulated signal further from the carrier.",
        ),
        IntParam(
            "quantize",
            "Quantize",
            0,
            64,
            30,
            intensity="inverted",
            help="Steps used to quantize the modulated signal — 0 disables quantizing; low nonzero "
            "values band the image most, higher values approach smooth precision.",
        ),
        BoolParam("negate", "Negate", False, help="Invert the resulting channel values."),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        h, w = img.shape[:2]
        rgb = img[..., :3].astype(np.float64)

        carrier = float(values["carrier"])
        bandwidth = float(values["bandwidth"])
        quant = int(values["quantize"])
        negate = bool(values["negate"])

        if w == 0 or h == 0:
            return img.copy()

        min_omega = 2 * np.pi / (0.05 * w)
        max_omega = 2 * np.pi / (300.0 * w)
        omega = float(_remap(np.sqrt(carrier), 0, 1, min_omega, max_omega))
        phase_mult = float(_remap(bandwidth**2, 0, 1, 0.05, 50.0))
        max_phase = phase_mult * omega
        min_phase = -max_phase

        alphas = [_alpha(c) for c in _CUTOFFS]

        first = _remap(rgb[:, 0, :], 0, 255, min_phase, max_phase)
        lpf_state = [first.copy(), first.copy(), first.copy()]
        sig_int = np.zeros((h, 3))
        pre_m = np.zeros((h, 3))
        dest = np.empty((h, w, 3))

        for x in range(w):
            sig = _remap(rgb[:, x, :], 0, 255, min_phase, max_phase)
            sig_int = sig_int + sig
            m = np.cos(omega * x + sig_int)
            if quant > 0:
                m = _remap(np.floor(_remap(m, -1, 1, 0, quant)), 0, quant, -1, 1)
            dem = np.abs(m - pre_m)
            pre_m = m
            for i, alpha in enumerate(alphas):
                lpf_state[i] = alpha * dem + (1 - alpha) * lpf_state[i]
                dem = lpf_state[i]
            v = np.clip(_remap(2 * (dem - omega), min_phase, max_phase, 0, 255), 0, 255)
            dest[:, x, :] = v

        if negate:
            dest = 255 - dest

        out = img.copy()
        out[..., :3] = dest.astype(np.uint8)
        return out
