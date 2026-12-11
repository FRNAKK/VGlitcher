"""Per-step mix (wet/dry) and masking — apply an effect to *part* of an image.

Every :class:`~vglitcher.pipeline.PipelineStep` carries a ``mask`` dict of
values shaped by :data:`MASK_PARAMS` (same convention as an effect's
``values``, so the GUI can reuse ``ParamPanel`` as-is instead of growing a
bespoke widget). :func:`apply_mix` blends the effect's output back over its
input, weighted by ``amount`` and by an optional mask shape.

Geometry is expressed in *fractions* of the image (0..1), never in pixels —
a mask set up on a preview-sized render must mean the same thing at full
resolution (lesson of D34/D35: absolute units silently stop mattering as
resolution grows).

Qt-free, like the rest of the package.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from vglitcher.blend import BLEND_MODES
from vglitcher.base import BoolParam, EnumParam, FloatParam, IntParam, Param

MASK_SHAPES = ("none", "rect", "radial", "linear", "painted", "luma")

# In-memory registry of painted-mask rasters (Stage 5 of the pro-UI-tools
# plan), keyed by the `mask_id` a step's mask dict carries — never
# serialized (a preset/project only ever stores the id, see
# Glitcher's serialize.py's step_from_dict), same "process-global registry"
# shape as registry.py's effect classes and
# Glitcher's custom_effects.py's custom effects. This is how a painted mask's
# pixels reach `build_mask` from `Pipeline.apply`/`render_document` without
# threading a raster-lookup callback through every render call site
# (CLI/workers included) — whoever painted or loaded the raster registers
# it here once, and every subsequent render (GUI, worker, CLI) just finds it.
_painted_mask_rasters: dict[str, np.ndarray] = {}


def register_painted_mask(mask_id: str, raster: np.ndarray) -> None:
    """Register (or replace) a painted mask's pixels — an (H, W) or
    (H, W, 1) grayscale array, 0-255. Called after every brush stroke onto
    the mask, and when a project/preset's sidecar PNG is loaded."""
    _painted_mask_rasters[mask_id] = raster


def get_painted_mask(mask_id: str) -> np.ndarray | None:
    return _painted_mask_rasters.get(mask_id)


def forget_painted_mask(mask_id: str) -> None:
    _painted_mask_rasters.pop(mask_id, None)

MASK_PARAMS: tuple[Param, ...] = (
    FloatParam(
        "amount",
        "Mix",
        0.0,
        1.0,
        1.0,
        step=0.05,
        help="How much of this effect to blend back over the original — 1.0 = full effect, "
        "0.5 = half strength, 0.0 = off.",
    ),
    EnumParam(
        "shape",
        "Mask",
        MASK_SHAPES,
        "none",
        help="Restrict the effect to a region: none = whole image, rect = a box, "
        "radial = a circle, linear = a gradient across the image, painted = a mask "
        "drawn by hand with the Paint Mask brush, luma = follow the brightness of the input "
        "(between Luma low and Luma high).",
    ),
    EnumParam(
        "blend",
        "Blend",
        tuple(BLEND_MODES),
        "normal",
        help="How the effect's output combines with its input before Mix and the mask are "
        "applied: the same modes as the layer blend (normal = plain replace).",
    ),
    FloatParam(
        "x",
        "Center X",
        0.0,
        1.0,
        0.5,
        step=0.05,
        intensity="none",
        help="Horizontal center of the mask, as a fraction of the width.",
    ),
    FloatParam(
        "y",
        "Center Y",
        0.0,
        1.0,
        0.5,
        step=0.05,
        intensity="none",
        help="Vertical center of the mask, as a fraction of the height.",
    ),
    FloatParam(
        "size",
        "Size",
        0.0,
        1.0,
        0.35,
        step=0.05,
        help="Half-size of the box / radius of the circle, as a fraction of the image. "
        "Unused by the linear gradient.",
    ),
    FloatParam(
        "feather",
        "Feather",
        0.0,
        1.0,
        0.1,
        step=0.05,
        intensity="none",
        help="Softness of the mask edge — 0 = hard cut, 1 = very gradual fade.",
    ),
    IntParam(
        "angle",
        "Angle (deg)",
        0,
        359,
        0,
        intensity="none",
        help="Direction of the linear gradient. Unused by the other shapes.",
    ),
    FloatParam(
        "luma_low",
        "Luma low",
        0.0,
        1.0,
        0.5,
        step=0.05,
        intensity="none",
        help="Luma mask: brightness (0 = black, 1 = white) above which the effect starts "
        "to apply. Raising it shrinks the masked area. Only used by the luma mask.",
    ),
    FloatParam(
        "luma_high",
        "Luma high",
        0.0,
        1.0,
        1.0,
        step=0.05,
        intensity="none",
        help="Luma mask: brightness above which the effect stops applying. "
        "Only used by the luma mask.",
    ),
    BoolParam(
        "invert",
        "Invert mask",
        False,
        help="Swap masked and unmasked areas — glitch everything *except* the region.",
    ),
)

DEFAULT_MASK: dict[str, Any] = {p.name: p.default for p in MASK_PARAMS}


def default_mask() -> dict[str, Any]:
    """A fresh copy of the neutral mask (full strength, no shape)."""
    return dict(DEFAULT_MASK)


def sanitize_mask(provided: dict[str, Any]) -> dict[str, Any]:
    """Merge a loaded mask dict over the defaults, replacing any invalid value
    (null, NaN, wrong type, unknown shape/blend, out of range) with its
    default — a hand-edited or foreign preset never reaches ``apply_mix``
    with something that would raise. Unknown keys are dropped; ``luma_low``
    above ``luma_high`` is swapped."""
    out = dict(DEFAULT_MASK)
    for p in MASK_PARAMS:
        if p.name not in provided:
            continue
        v = provided[p.name]
        if isinstance(p, BoolParam):
            ok = isinstance(v, bool)
        elif isinstance(p, EnumParam):
            ok = isinstance(v, str) and v in p.options
        else:
            ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            if ok:
                v = min(max(v, p.min), p.max)
                v = int(round(v)) if isinstance(p, IntParam) else float(v)
        if ok:
            out[p.name] = v
    if out["luma_low"] > out["luma_high"]:
        out["luma_low"], out["luma_high"] = out["luma_high"], out["luma_low"]
    return out


def is_neutral(values: dict[str, Any]) -> bool:
    """True when these values leave the effect's output untouched — the fast
    path taken by every step that never opened the mask panel."""
    return (
        float(values.get("amount", 1.0)) >= 1.0
        and values.get("shape", "none") == "none"
        and values.get("blend", "normal") == "normal"
    )


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Classic smoothstep, tolerant of a zero-width band (a hard edge)."""
    if edge1 <= edge0:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _resize_raster(raster: np.ndarray, height: int, width: int) -> np.ndarray:
    """A painted mask's raster, resized (bilinear) to the requested
    resolution and normalized to float32 [0, 1] — this is what lets the
    same painted mask apply correctly at preview scale and at full
    resolution, no extra bookkeeping needed."""
    arr = raster[..., 0] if raster.ndim == 3 else raster
    img = Image.fromarray(arr.astype(np.uint8), mode="L").resize((width, height), Image.BILINEAR)
    return np.array(img, dtype=np.float32) / 255.0


def build_mask(
    values: dict[str, Any],
    height: int,
    width: int,
    raster: np.ndarray | None = None,
    image: np.ndarray | None = None,
) -> np.ndarray | None:
    """Build an ``(H, W, 1)`` float32 mask in [0, 1], or ``None`` for no mask.

    1 = the effect applies here, 0 = the original shows through.

    ``raster`` overrides the painted-mask registry lookup for
    ``shape == "painted"`` — mainly so this stays testable without touching
    the module-global registry. Left ``None`` (the normal path), a painted
    mask with no registered raster (e.g. a preset shared without its
    sidecar PNG, Stage 5) degrades to no mask at all, not an error — the
    caller decides whether that's worth telling the user about.
    """
    shape = values.get("shape", "none")
    if shape not in MASK_SHAPES:
        raise ValueError(f"unknown mask shape {shape!r}")
    if shape == "none":
        return None
    if shape == "luma":
        if image is None:
            return None
        rgb = image[..., :3].astype(np.float32)
        luma = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]) / 255.0
        half = max(float(values.get("feather", 0.1)), 1e-6) * 0.5
        low, high = sorted((float(values.get("luma_low", 0.5)), float(values.get("luma_high", 1.0))))
        mask = _smoothstep(low - half, low + half, luma)
        if high < 1.0:  # 1.0 = no upper bound (pure white stays in)
            mask = mask * (1.0 - _smoothstep(high - half, high + half, luma))
        if values.get("invert", False):
            mask = 1.0 - mask
        return np.clip(mask, 0.0, 1.0).astype(np.float32)[..., None]
    if shape == "painted":
        if raster is None:
            mask_id = values.get("mask_id")
            raster = get_painted_mask(mask_id) if mask_id else None
        if raster is None:
            return None
        mask = _resize_raster(raster, height, width)
        if values.get("invert", False):
            mask = 1.0 - mask
        return np.clip(mask, 0.0, 1.0).astype(np.float32)[..., None]

    cx = float(values.get("x", 0.5))
    cy = float(values.get("y", 0.5))
    size = float(values.get("size", 0.35))
    feather = float(values.get("feather", 0.1))

    # Normalized coordinates; x is measured in units of the height so a
    # radial mask stays a circle on a non-square image.
    aspect = width / height if height else 1.0
    ys = (np.arange(height, dtype=np.float32) + 0.5) / max(1, height) - cy
    xs = ((np.arange(width, dtype=np.float32) + 0.5) / max(1, width) - cx) * aspect
    gy, gx = ys[:, None], xs[None, :]

    if shape == "rect":
        # Distance outside the box, per axis, then combine — a soft rounded
        # box, close enough to a feathered rectangle and fully vectorized.
        dx = np.abs(gx) - size * aspect
        dy = np.abs(gy) - size
        mask = 1.0 - np.maximum(
            _smoothstep(0.0, max(feather, 1e-6), dx), _smoothstep(0.0, max(feather, 1e-6), dy)
        )
    elif shape == "radial":
        dist = np.sqrt(gx**2 + gy**2)
        mask = 1.0 - _smoothstep(size, size + max(feather, 1e-6), dist)
    else:  # linear
        rad = np.radians(float(values.get("angle", 0)))
        projected = gx * np.cos(rad) + gy * np.sin(rad)
        half = max(feather, 1e-6) * 0.5
        mask = _smoothstep(-half, half, projected)

    if values.get("invert", False):
        mask = 1.0 - mask
    return np.clip(mask, 0.0, 1.0).astype(np.float32)[..., None]


def mask_overlay_geometry(values: dict[str, Any], width: int, height: int) -> dict[str, Any] | None:
    """Pixel-space geometry for drawing this mask's shape on the canvas
    (Stage 1 of the pro-UI-tools plan — see ``ui/preview.py``).

    Returns ``None`` for shape "none". Otherwise a dict with ``"shape"`` plus
    the parameters needed to draw two contours: a solid one at the exact
    ``build_mask`` 50% level, and a fainter dashed one at the point the
    feather fully bottoms out (mask ≈ 0) — derived analytically from the
    same formulas ``build_mask`` uses, not approximated, so the two stay in
    sync by construction (and are covered by
    ``tests/test_mask.py::test_overlay_geometry_matches_build_mask``, which
    samples points on the solid contour and checks ``build_mask`` there is
    indeed ≈0.5, catching the classic non-square-image aspect-ratio mistake:
    using ``*width`` instead of ``*height`` for a radius).

    All lengths are in document pixels — the caller (``MainWindow``) scales
    them by the current preview scale before handing them to
    ``PreviewLabel.set_mask_overlay``.
    """
    shape = values.get("shape", "none")
    if shape not in MASK_SHAPES:
        raise ValueError(f"unknown mask shape {shape!r}")
    if shape in ("none", "painted", "luma"):
        # A painted mask has no geometric contour to draw here — its own
        # on-canvas feedback is the red quick-mask overlay shown only while
        # "Paint Mask" is active (see ui/main_window.py), not this
        # always-on Stage 1 overlay.
        return None

    cx = float(values.get("x", 0.5)) * width
    cy = float(values.get("y", 0.5)) * height
    size = float(values.get("size", 0.35))
    feather = float(values.get("feather", 0.1))
    invert = bool(values.get("invert", False))

    if shape == "rect":
        return {
            "shape": "rect",
            "cx": cx,
            "cy": cy,
            "half_w_mid": size * width + feather * height / 2,
            "half_h_mid": size * height + feather * height / 2,
            "half_w_outer": size * width + feather * height,
            "half_h_outer": size * height + feather * height,
            "invert": invert,
        }
    if shape == "radial":
        return {
            "shape": "radial",
            "cx": cx,
            "cy": cy,
            "r_mid": (size + feather / 2) * height,
            "r_outer": (size + feather) * height,
            "invert": invert,
        }
    # linear
    rad = math.radians(float(values.get("angle", 0)))
    return {
        "shape": "linear",
        "cx": cx,
        "cy": cy,
        "nx": math.cos(rad),
        "ny": math.sin(rad),
        "offset": feather * height / 2,
        "invert": invert,
    }


def apply_mix(original: np.ndarray, result: np.ndarray, values: dict[str, Any]) -> np.ndarray:
    """Blend ``result`` back over ``original`` per ``values`` (see MASK_PARAMS).

    Returns ``result`` untouched when the mix is neutral, or when the effect
    changed the array's shape (nothing sensible to blend against).
    """
    if is_neutral(values) or original.shape != result.shape:
        return result

    amount = float(np.clip(values.get("amount", 1.0), 0.0, 1.0))
    mask = build_mask(values, original.shape[0], original.shape[1], image=original)
    weight = np.float32(amount) if mask is None else (mask * amount)

    orig_f = original.astype(np.float32)
    res_f = result.astype(np.float32)
    mode = values.get("blend", "normal")
    if mode not in BLEND_MODES:
        raise ValueError(f"unknown blend mode {mode!r}")
    if mode != "normal":
        # RGB only: the alpha channel (if any) stays the effect's own.
        src = res_f[..., :3] / 255.0
        rgb = BLEND_MODES[mode](orig_f[..., :3] / 255.0, src)
        if original.shape[-1] == 4:  # W3C: Cs' = (1 - ab) * Cs + ab * B(Cb, Cs)
            ab = orig_f[..., 3:4] / 255.0
            rgb = (1.0 - ab) * src + ab * rgb
        rgb = rgb * 255.0
        res_f = np.concatenate([rgb, res_f[..., 3:]], axis=-1)
    blended = orig_f * (1.0 - weight) + res_f * weight
    return np.clip(blended + 0.5, 0, 255).astype(np.uint8)
