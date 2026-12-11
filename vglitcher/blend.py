"""Blend modes (W3C "Compositing and Blending Level 1"), Qt-free.

Every function takes ``base`` and ``src`` as float32 ``(..., 3)`` arrays in
[0, 1] and returns the blended colour, same shape. Fully vectorized, no
per-pixel loop. Used by layer compositing (``Glitcher's canvas.py``) and by the
per-step blend (``mask.py``).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

RGBFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
_EPS = np.float32(1e-6)


def _normal(base, src):
    return src


def _multiply(base, src):
    return base * src


def _screen(base, src):
    return 1.0 - (1.0 - base) * (1.0 - src)


def _add(base, src):
    return np.clip(base + src, 0.0, 1.0)


def _subtract(base, src):
    return np.clip(base - src, 0.0, 1.0)


def _difference(base, src):
    return np.abs(base - src)


def _darken(base, src):
    return np.minimum(base, src)


def _lighten(base, src):
    return np.maximum(base, src)


def _hard_light(base, src):
    return np.where(src <= 0.5, base * 2.0 * src, _screen(base, 2.0 * src - 1.0))


def _overlay(base, src):
    return _hard_light(src, base)


def _soft_light(base, src):
    d = np.where(base <= 0.25, ((16.0 * base - 12.0) * base + 4.0) * base, np.sqrt(base))
    return np.where(src <= 0.5, base - (1.0 - 2.0 * src) * base * (1.0 - base), base + (2.0 * src - 1.0) * (d - base))


def _color_dodge(base, src):
    out = np.minimum(1.0, base / np.maximum(1.0 - src, _EPS))
    out = np.where(src >= 1.0, 1.0, out)
    return np.where(base <= 0.0, 0.0, out)


def _color_burn(base, src):
    out = 1.0 - np.minimum(1.0, (1.0 - base) / np.maximum(src, _EPS))
    out = np.where(src <= 0.0, 0.0, out)
    return np.where(base >= 1.0, 1.0, out)


def _exclusion(base, src):
    return base + src - 2.0 * base * src


# --- non-separable modes -------------------------------------------------


def _lum(c):
    return (0.3 * c[..., 0:1] + 0.59 * c[..., 1:2] + 0.11 * c[..., 2:3]).astype(np.float32)


def _clip_color(c):
    lum = _lum(c)
    mn = c.min(axis=-1, keepdims=True)
    mx = c.max(axis=-1, keepdims=True)
    c = np.where(mn < 0.0, lum + (c - lum) * lum / np.maximum(lum - mn, _EPS), c)
    return np.where(mx > 1.0, lum + (c - lum) * (1.0 - lum) / np.maximum(mx - lum, _EPS), c)


def _set_lum(c, lum):
    return _clip_color(c + (lum - _lum(c)))


def _sat(c):
    return c.max(axis=-1, keepdims=True) - c.min(axis=-1, keepdims=True)


def _set_sat(c, sat):
    mn = c.min(axis=-1, keepdims=True)
    rng = _sat(c)
    return np.where(rng > _EPS, (c - mn) * sat / np.maximum(rng, _EPS), 0.0).astype(np.float32)


def _hue(base, src):
    return _set_lum(_set_sat(src, _sat(base)), _lum(base))


def _saturation(base, src):
    return _set_lum(_set_sat(base, _sat(src)), _lum(base))


def _color(base, src):
    return _set_lum(src, _lum(base))


def _luminosity(base, src):
    return _set_lum(base, _lum(src))


BLEND_MODES: dict[str, RGBFn] = {
    "normal": _normal,
    "multiply": _multiply,
    "screen": _screen,
    "add": _add,
    "subtract": _subtract,
    "difference": _difference,
    "darken": _darken,
    "lighten": _lighten,
    "overlay": _overlay,
    "soft_light": _soft_light,
    "hard_light": _hard_light,
    "color_dodge": _color_dodge,
    "color_burn": _color_burn,
    "exclusion": _exclusion,
    "hue": _hue,
    "saturation": _saturation,
    "color": _color,
    "luminosity": _luminosity,
}
