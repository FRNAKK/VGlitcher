"""Effect chains and audio bindings.

A *chain* is an ordered list of ``PipelineStep`` (effect + parameter values + mask).
A *binding* ties one numeric parameter of one step to an audio feature:

    value(frame) = clamp(base + amount * (max - min) * feature(frame), min, max)

``amount`` is signed in [-1, 1]: a positive amount pushes the parameter up as the sound
gets louder, a negative one pushes it down. Bindings never change the stored values;
``resolve_values`` returns fresh dictionaries for each frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from vglitcher.audio import FEATURES
from vglitcher.base import BoolParam, EnumParam, FloatParam, IntParam, Param
from vglitcher.pipeline import PipelineStep
from vglitcher.registry import get_effect


@dataclass(frozen=True)
class Binding:
    step: int
    param: str
    source: str
    amount: float

    def __post_init__(self) -> None:
        if self.source not in FEATURES:
            raise ValueError(f"unknown audio source '{self.source}' (expected one of {', '.join(FEATURES)})")
        if not -1.0 <= self.amount <= 1.0:
            raise ValueError(f"binding amount must be between -1 and 1, got {self.amount}")
        if self.step < 0:
            raise ValueError("binding step index must be >= 0")


def build_step(effect_name: str, overrides: dict[str, Any] | None = None) -> PipelineStep:
    """Create a step for a registered effect with its defaults, then apply overrides."""
    effect = get_effect(effect_name)()
    step = PipelineStep.from_effect(effect)
    if overrides:
        for key, value in overrides.items():
            param = find_param(effect, key)
            step.values[key] = coerce_value(param, value)
    return step


def find_param(effect, name: str) -> Param:
    for param in effect.params:
        if param.name == name:
            return param
    known = ", ".join(p.name for p in effect.params)
    raise KeyError(f"effect '{effect.name}' has no parameter '{name}' (available: {known})")


def coerce_value(param: Param, value: Any) -> Any:
    """Convert text from the command line (or JSON) to the parameter's type and range."""
    if isinstance(param, BoolParam):
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"'{param.name}' expects true/false, got {value!r}")
    if isinstance(param, EnumParam):
        if value not in param.options:
            raise ValueError(f"'{param.name}' must be one of {', '.join(param.options)}, got {value!r}")
        return value
    if isinstance(param, IntParam):
        number = int(round(float(value)))
        return min(max(number, param.min), param.max)
    if isinstance(param, FloatParam):
        return min(max(float(value), param.min), param.max)
    raise TypeError(f"unsupported parameter type for {param.name}")


def parse_effect_spec(spec: str) -> tuple[str, dict[str, str]]:
    """Parse ``"rgb_shift:r_dx=20,b_dx=-20"`` into ``("rgb_shift", {"r_dx": "20", ...})``."""
    name, _, rest = spec.partition(":")
    name = name.strip()
    if not name:
        raise ValueError(f"effect spec '{spec}' has no effect name")
    overrides: dict[str, str] = {}
    for item in filter(None, (part.strip() for part in rest.split(","))):
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"expected key=value in effect spec, got '{item}'")
        overrides[key.strip()] = value.strip()
    return name, overrides


def parse_binding(spec: str) -> Binding:
    """Parse ``"STEP:PARAM:SOURCE:AMOUNT"``, e.g. ``"0:r_dx:low:0.8"``."""
    parts = spec.split(":")
    if len(parts) != 4:
        raise ValueError(f"binding must look like STEP:PARAM:SOURCE:AMOUNT, got '{spec}'")
    step, param, source, amount = parts
    return Binding(step=int(step), param=param.strip(), source=source.strip(), amount=float(amount))


def validate_bindings(steps: Sequence[PipelineStep], bindings: Iterable[Binding]) -> None:
    """Check every binding points at a numeric parameter of an existing step."""
    for binding in bindings:
        if binding.step >= len(steps):
            raise ValueError(f"binding targets step {binding.step}, but the chain has {len(steps)} steps")
        effect = steps[binding.step].effect
        param = find_param(effect, binding.param)
        if not isinstance(param, (IntParam, FloatParam)):
            raise ValueError(f"'{binding.param}' of '{effect.name}' is not numeric and cannot follow audio")


def resolve_values(
    steps: Sequence[PipelineStep],
    bindings: Sequence[Binding],
    features: dict[str, float],
) -> list[dict[str, Any]]:
    """Parameter values for one frame: stored values with every binding applied."""
    by_step: dict[int, list[Binding]] = {}
    for binding in bindings:
        by_step.setdefault(binding.step, []).append(binding)

    resolved: list[dict[str, Any]] = []
    for index, step in enumerate(steps):
        values = dict(step.values)
        for binding in by_step.get(index, ()):
            param = find_param(step.effect, binding.param)
            level = min(max(float(features.get(binding.source, 0.0)), 0.0), 1.0)
            moved = float(values[binding.param]) + binding.amount * (param.max - param.min) * level
            values[binding.param] = coerce_value(param, moved)
        resolved.append(values)
    return resolved

