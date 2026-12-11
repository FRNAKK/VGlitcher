"""Decompose Paint — recursive quadtree segmentation with per-block fill styles.

Ported from old/decompose_paint_w_notes.pde: each RGBA channel plane is split
by a region quadtree (finer where the block straddles an edge, bounded by
min/max block size), then every leaf block is repainted uniformly according
to ``style``. The original alternated block type and division mode per
channel and per mouse click; here the same style is applied to every channel
plane for a deterministic, single-pass effect, and the edge test is a
simplified mean-absolute-deviation of the block's border instead of the
original's histogram statistic — same "does this block straddle an edge"
purpose, less code.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from vglitcher.base import BaseEffect, EnumParam, FloatParam, IntParam
from vglitcher.registry import register_effect

Block = tuple[int, int, int, int]  # x, y, sx, sy


def _edge_score(plane: np.ndarray, x: int, y: int, sx: int, sy: int) -> float:
    top = plane[y, x : x + sx]
    bottom = plane[y + sy - 1, x : x + sx]
    left = plane[y + 1 : y + sy - 1, x]
    right = plane[y + 1 : y + sy - 1, x + sx - 1]
    midy, midx = y + sy // 2, x + sx // 2
    hline = plane[midy, x + 1 : x + sx - 1]
    vline = plane[y + 1 : y + sy - 1, midx]
    samples = np.concatenate([top, bottom, left, right, hline, vline]).astype(np.float64)
    if samples.size == 0:
        return 0.0
    return float(np.mean(np.abs(samples - samples.mean())))


def _segment(
    plane: np.ndarray,
    x: int,
    y: int,
    sx: int,
    sy: int,
    min_size: int,
    max_size: int,
    threshold: float,
    rng: random.Random,
    out: list[Block],
) -> None:
    if sx <= 1 or sy <= 1:
        out.append((x, y, max(sx, 1), max(sy, 1)))
        return

    needs_split = sx > max_size or sy > max_size
    if not needs_split and sx > min_size and sy > min_size:
        needs_split = _edge_score(plane, x, y, sx, sy) > threshold

    if not needs_split:
        out.append((x, y, sx, sy))
        return

    midx = min(max(int(rng.uniform(sx * 0.25, sx * 0.75)), 1), sx - 1)
    midy = min(max(int(rng.uniform(sy * 0.25, sy * 0.75)), 1), sy - 1)
    _segment(plane, x, y, midx, midy, min_size, max_size, threshold, rng, out)
    _segment(plane, x + midx, y, sx - midx, midy, min_size, max_size, threshold, rng, out)
    _segment(plane, x, y + midy, midx, sy - midy, min_size, max_size, threshold, rng, out)
    _segment(plane, x + midx, y + midy, sx - midx, sy - midy, min_size, max_size, threshold, rng, out)


def _fill_block(
    src_plane: np.ndarray, dst_plane: np.ndarray, block: Block, style: str, rng: random.Random
) -> None:
    x, y, sx, sy = block
    region = src_plane[y : y + sy, x : x + sx]
    if style == "one_color":
        dst_plane[y : y + sy, x : x + sx] = region[sy // 2, sx // 2]
    elif style == "sort":
        dst_plane[y : y + sy, x : x + sx] = np.sort(region, axis=None).reshape(sy, sx)
    elif style == "light":
        dst_plane[y : y + sy, x : x + sx] = region.max()
    elif style == "dark":
        dst_plane[y : y + sy, x : x + sx] = region.min()
    else:  # "stripes_v" / "stripes_h"
        lo, hi = int(region.min()), int(region.max())
        if style == "stripes_v":
            n = rng.randint(1, max(2, sx))
            cols = np.arange(sx)
            block_vals = np.where((cols % n) < (n // 2 + 1), hi, lo)[None, :]
        else:
            n = rng.randint(1, max(2, sy))
            rows = np.arange(sy)
            block_vals = np.where((rows % n) < (n // 2 + 1), hi, lo)[:, None]
        dst_plane[y : y + sy, x : x + sx] = block_vals


@register_effect
class DecomposePaint(BaseEffect):
    name: str = "decompose_paint"
    label: str = "Decompose Paint"
    category: str = "Generative & Painterly"
    description: str = (
        "Splits each color plane into a quadtree of blocks (finer over detailed edges, coarser "
        "over flat areas), then repaints every block with a single flat style."
    )
    params: tuple = (
        IntParam(
            "min_size",
            "Min block (px)",
            2,
            64,
            8,
            help="Smallest block edge the quadtree is allowed to stop splitting at.",
        ),
        IntParam(
            "max_size",
            "Max block (px)",
            8,
            256,
            64,
            help="Blocks larger than this are always split further, even over flat areas.",
        ),
        FloatParam(
            "threshold",
            "Edge threshold",
            1.0,
            100.0,
            20.0,
            step=1.0,
            help="Edge score a block must exceed to keep splitting — higher means blocks split "
            "less often, leaving bigger, more abstracted flat regions.",
        ),
        EnumParam(
            "style",
            "Block style",
            ("one_color", "sort", "light", "dark", "stripes_v", "stripes_h"),
            "one_color",
            help="How each leaf block is repainted: flat center color, sorted pixels, lightest/"
            "darkest, or striped between the block's lightest and darkest value.",
        ),
        IntParam("seed", "Seed", 0, 9999, 0, intensity="none", help="Random seed for the quadtree split points and stripe spacing."),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        h, w = img.shape[:2]
        min_size = int(values["min_size"])
        max_size = max(int(values["max_size"]), min_size + 1)
        threshold = float(values["threshold"])
        style = values["style"]
        seed = int(values["seed"])

        out = img.copy()
        for ch in range(4):
            plane = img[:, :, ch]
            dst_plane = out[:, :, ch]
            rng = random.Random(seed * 4 + ch)
            blocks: list[Block] = []
            _segment(plane, 0, 0, w, h, min_size, max_size, threshold, rng, blocks)
            for block in blocks:
                _fill_block(plane, dst_plane, block, style, rng)
        return out
