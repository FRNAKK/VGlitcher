"""Pixel sort effect — ported from ASDFPixelSort.pde (Kim Asendorf).

For each row (or column), find runs of pixels matching a threshold criterion and
sort them by RGBA value. Three modes: brightness, white, black.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from vglitcher.base import BaseEffect, BoolParam, EnumParam, IntParam
from vglitcher.registry import register_effect


_COLOR_KEY_BITS = 24
_COLOR_KEY_MAX = (1 << _COLOR_KEY_BITS) - 1


def _sort_runs(img: np.ndarray, mode: str, threshold: int, reverse: bool = False) -> np.ndarray:
    """Sort runs of pixels along axis=1 (each row of ``img`` independently).

    Vectorized across the whole image at once (no per-row/per-run Python
    loop — a real bottleneck at high resolutions: a single argsort per row
    of ``(group_id, color)`` keys reproduces the same result as sorting each
    run separately, since the group id dominates the ordering and groups
    stay in their original left-to-right order.
    """
    out = img.copy()
    rgb = out[:, :, :3].astype(np.float32)
    metric = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.uint8)
    if mode == "bright":
        mask = metric > threshold
    else:  # "white" and "black" both select the darker side of the threshold
        mask = metric < threshold

    h, w = mask.shape
    change = np.empty((h, w), dtype=bool)
    change[:, 0] = True
    change[:, 1:] = mask[:, 1:] != mask[:, :-1]
    group_id = np.cumsum(change, axis=1).astype(np.uint64) - 1

    color_key = (
        out[:, :, 0].astype(np.uint64) << 16
        | out[:, :, 1].astype(np.uint64) << 8
        | out[:, :, 2].astype(np.uint64)
    )
    if reverse:
        color_key = _COLOR_KEY_MAX - color_key
    within_group = np.where(mask, color_key, 0)
    sort_key = (group_id << _COLOR_KEY_BITS) | within_group

    order = np.argsort(sort_key, axis=1, kind="stable")
    rows = np.arange(h)[:, None]
    return out[rows, order]


@register_effect
class PixelSort(BaseEffect):
    name: str = "pixel_sort"
    label: str = "Pixel Sort"
    category: str = "Pixel Displacement"
    description: str = (
        "Sorts runs of pixels that pass a brightness threshold, ported from "
        "Kim Asendorf's ASDFPixelSort."
    )
    params: tuple = (
        EnumParam(
            "mode",
            "Mode",
            ("bright", "white", "black"),
            "bright",
            help="Which pixels qualify for sorting: brighter than threshold, whiter, or blacker.",
        ),
        IntParam(
            "threshold",
            "Threshold",
            0,
            255,
            60,
            help=(
                "Cutoff used to select pixel runs for sorting — higher always "
                "selects more of the image, in every mode."
            ),
        ),
        EnumParam(
            "direction",
            "Direction",
            ("horizontal", "vertical", "both", "angle"),
            "horizontal",
            help="Sort along rows, columns, both, or a custom diagonal angle.",
        ),
        IntParam(
            "angle",
            "Angle (deg)",
            0,
            359,
            45,
            intensity="none",
            help="Diagonal sort direction in degrees, used only when Direction is 'angle'.",
        ),
        BoolParam("reverse", "Reverse sort", False, help="Reverse the sort order within each run."),
    )

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        out = img
        mode = values["mode"]
        threshold = int(values["threshold"])
        direction = values["direction"]
        reverse = bool(values["reverse"])

        # `_sort_runs`'s "bright" mask (metric > threshold) runs the opposite
        # direction from "white"/"black" (metric < threshold): a higher
        # threshold there means *fewer* pixels qualify, i.e. less glitch —
        # backwards from every other mode and from `threshold`'s "normal"
        # mood/randomizer intensity tag. Flip it here, at the public
        # apply() boundary, so "higher threshold = more glitch" holds for
        # every mode without touching `_sort_runs` itself or its existing
        # byte-exact regression tests against the historical algorithm.
        if mode == "bright":
            threshold = 255 - threshold

        if direction in ("horizontal", "both"):
            out = _sort_runs(out, mode, threshold, reverse)

        if direction in ("vertical", "both"):
            t = out.transpose(1, 0, 2).copy()
            t = _sort_runs(t, mode, threshold, reverse)
            out = t.transpose(1, 0, 2).copy()

        if direction == "angle":
            angle = int(values["angle"]) % 360
            h, w = img.shape[:2]
            rotated = Image.fromarray(out, mode="RGBA").rotate(angle, resample=Image.BICUBIC, expand=True)
            sorted_arr = _sort_runs(np.array(rotated), mode, threshold, reverse)
            back = Image.fromarray(sorted_arr, mode="RGBA").rotate(-angle, resample=Image.BICUBIC)
            bw, bh = back.size
            left, top = (bw - w) // 2, (bh - h) // 2
            out = np.array(back.crop((left, top, left + w, top + h)))

        return out.copy() if out is img else out
