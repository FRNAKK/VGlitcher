"""Effect framework: BaseEffect + Parameter dataclasses.

An effect declares typed parameters; the GUI auto-generates widgets from them.
Effects receive an immutable input array and return a new array — never mutate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class IntParam:
    name: str
    label: str
    min: int
    max: int
    default: int
    step: int = 1
    help: str = ""
    # "normal": higher value = more glitchy. "inverted": lower = more glitchy
    # (e.g. JPEG quality). "none": no glitchiness direction (an internal RNG
    # seed, a pure phase) — always sampled uniformly regardless of mood.
    intensity: str = "normal"


@dataclass(frozen=True)
class FloatParam:
    name: str
    label: str
    min: float
    max: float
    default: float
    step: float = 0.01
    help: str = ""
    intensity: str = "normal"


@dataclass(frozen=True)
class EnumParam:
    name: str
    label: str
    options: tuple[str, ...]
    default: str
    help: str = ""


@dataclass(frozen=True)
class BoolParam:
    name: str
    label: str
    default: bool
    help: str = ""


Param = IntParam | FloatParam | EnumParam | BoolParam

# Fixed taxonomy for the "+ Add effect" menus (grouped once the flat list
# passed ~25 entries) — every built-in effect must declare one of these
# (enforced by tests/test_effects.py); a dynamically-built custom effect
# (Glitcher's custom_effects.py) is left on the BaseEffect default below
# instead, since it's a user-composed bundle, not a single glitch technique.
EFFECT_CATEGORIES = (
    "Pixel Displacement",
    "Corruption & Compression",
    "Color & Tone",
    "Analog & Broadcast",
    "Geometric & Optical",
    "Generative & Painterly",
    "Custom",
)


class BaseEffect:
    """Subclasses set `name`, `label`, `params` and implement `apply`."""

    name: str = "base"
    label: str = "Base"
    description: str = ""
    category: str = "Custom"
    params: tuple[Param, ...] = ()

    def default_values(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params}

    def apply(self, img: np.ndarray, values: dict[str, Any]) -> np.ndarray:
        """Override. `img` is (H, W, 4) uint8 RGBA. Return a new array."""
        raise NotImplementedError
