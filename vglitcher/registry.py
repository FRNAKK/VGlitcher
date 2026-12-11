"""Global registry of available effects.

Effect modules call `register_effect(EffectClass)` at import time.
The GUI calls `all_effects()` to populate the "Add Effect" menu.
"""

from __future__ import annotations

from vglitcher.base import BaseEffect

_REGISTRY: dict[str, type[BaseEffect]] = {}


def register_effect(cls: type[BaseEffect]) -> type[BaseEffect]:
    if not cls.name or cls.name == "base":
        raise ValueError(f"Effect {cls.__name__} must define a non-default `name`")
    if cls.name in _REGISTRY:
        raise ValueError(f"Effect name '{cls.name}' already registered")
    _REGISTRY[cls.name] = cls
    return cls


def get_effect(name: str) -> type[BaseEffect]:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown effect: {name}")
    return _REGISTRY[name]


def is_registered(name: str) -> bool:
    return name in _REGISTRY


def unregister_effect(name: str) -> None:
    """Remove an effect from the registry, if present.

    Only meant for custom effects (deleted by the user) and test teardown —
    built-in effects are never unregistered.
    """
    _REGISTRY.pop(name, None)


def all_effects() -> list[type[BaseEffect]]:
    return sorted(_REGISTRY.values(), key=lambda c: c.label)
