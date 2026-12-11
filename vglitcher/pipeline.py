"""Pipeline: ordered list of effect steps applied left-to-right."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vglitcher.base import BaseEffect
from vglitcher.mask import apply_mix, default_mask


@dataclass
class PipelineStep:
    effect: BaseEffect
    values: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    locked: bool = False
    # Per-step wet/dry mix + optional mask region — see mask.py.
    # Neutral by default, so a step that never touches it costs nothing.
    mask: dict[str, Any] = field(default_factory=default_mask)

    @classmethod
    def from_effect(cls, effect: BaseEffect) -> "PipelineStep":
        return cls(effect=effect, values=effect.default_values(), enabled=True)


@dataclass
class Pipeline:
    steps: list[PipelineStep] = field(default_factory=list)

    def apply(self, img: np.ndarray) -> np.ndarray:
        out = img
        for step in self.steps:
            if not step.enabled:
                continue
            out = apply_mix(out, step.effect.apply(out, step.values), step.mask)
        return out
