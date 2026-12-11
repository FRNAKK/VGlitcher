"""Neon edges — Sobel outlines in glowing colour over a darkened image."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from vglitcher.base import BaseEffect, EnumParam, FloatParam
from vglitcher.registry import register_effect

_COLORS = {
    "cyan": (0.0, 1.0, 1.0),
    "magenta": (1.0, 0.1, 0.9),
    "lime": (0.5, 1.0, 0.1),
    "orange": (1.0, 0.5, 0.0),
}

_STRIP = 512


def _sobel(luma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.pad(luma, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return gx, gy


@register_effect
class NeonEdges(BaseEffect):
    name: str = "neon_edges"
    label: str = "Neon Edges"
    category: str = "Generative & Painterly"
    description: str = (
        "Finds edges with a Sobel filter and redraws them as glowing neon lines over a darkened "
        "copy of the image."
    )
    params: tuple = (
        FloatParam(
            "gain",
            "Edge gain",
            0.5,
            8.0,
            3.0,
            step=0.1,
            help="How strongly edges are amplified: higher picks up fainter edges.",
        ),
        FloatParam(
            "glow",
            "Glow",
            0.0,
            0.03,
            0.004,
            step=0.0005,
            help="Blur radius of the glow as a fraction of the image width.",
        ),
        FloatParam(
            "darken",
            "Darken",
            0.0,
            1.0,
            0.7,
            intensity="none",
            help="How much the original image is darkened under the lines (1 = black background).",
        ),
        EnumParam(
            "color",
            "Colour",
            ("cyan", "magenta", "lime", "orange", "rainbow", "source"),
            "cyan",
            help="Line colour: a fixed neon, 'rainbow' (hue follows edge direction) or 'source' "
            "(the image's own colours).",
        ),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        h, w = img.shape[:2]
        radius = float(values["glow"]) * w
        halo = int(radius * 3) + 2  # rows of context so strips match a whole-image pass
        out = img.copy()
        for y0 in range(0, h, _STRIP):
            y1 = min(h, y0 + _STRIP)
            a, b = max(0, y0 - halo), min(h, y1 + halo)
            res = _render(img[a:b, :, :3], values, radius)
            out[y0:y1, :, :3] = res[y0 - a : y1 - a]
        return out


def _render(rgb8: np.ndarray, values: dict[str, Any], radius: float) -> np.ndarray:
    rgb = rgb8.astype(np.float32) / 255.0
    luma = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gx, gy = _sobel(luma)
    mag = np.clip(np.hypot(gx, gy) * float(values["gain"]), 0.0, 1.0)

    color = str(values["color"])
    if color == "source":
        tint = np.clip(rgb * 1.5, 0, 1)
    elif color == "rainbow":
        theta = np.arctan2(gy, gx)[..., None] + np.array([0.0, 2.094, 4.189], dtype=np.float32)
        tint = 0.5 + 0.5 * np.cos(theta)
    else:
        tint = np.asarray(_COLORS[color], dtype=np.float32)
    lines = mag[..., None] * tint

    if radius >= 0.5:
        glow_img = Image.fromarray((np.clip(lines, 0, 1) * 255).astype(np.uint8), "RGB")
        glow_img = glow_img.filter(ImageFilter.GaussianBlur(radius))
        lines = np.clip(lines + np.asarray(glow_img, dtype=np.float32) / 255.0 * 2.0, 0, 1)

    res = rgb * (1.0 - float(values["darken"])) + lines
    return (np.clip(res, 0, 1) * 255).astype(np.uint8)
