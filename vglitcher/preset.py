"""Presets: a chain and its audio bindings saved as a JSON file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vglitcher.chain import Binding, build_step, validate_bindings
from vglitcher.mask import default_mask, sanitize_mask
from vglitcher.pipeline import PipelineStep

FORMAT = "vglitcher-preset"
VERSION = 1


def to_dict(steps: list[PipelineStep], bindings: list[Binding]) -> dict[str, Any]:
    return {
        "format": FORMAT,
        "version": VERSION,
        "steps": [
            {
                "effect": step.effect.name,
                "enabled": step.enabled,
                "values": dict(step.values),
                # Store the mask only when it does something, to keep presets short.
                **({"mask": dict(step.mask)} if step.mask != default_mask() else {}),
            }
            for step in steps
        ],
        "bindings": [
            {"step": b.step, "param": b.param, "source": b.source, "amount": b.amount}
            for b in bindings
        ],
    }


def from_dict(data: dict[str, Any]) -> tuple[list[PipelineStep], list[Binding]]:
    if data.get("format") != FORMAT:
        raise ValueError("not a VGlitcher preset")
    if data.get("version") != VERSION:
        raise ValueError(f"unsupported preset version {data.get('version')!r}")

    steps: list[PipelineStep] = []
    for raw in data.get("steps", []):
        step = build_step(raw["effect"], raw.get("values"))
        step.enabled = bool(raw.get("enabled", True))
        if "mask" in raw:
            step.mask = sanitize_mask(raw["mask"])
        steps.append(step)

    bindings = [
        Binding(step=int(b["step"]), param=str(b["param"]), source=str(b["source"]), amount=float(b["amount"]))
        for b in data.get("bindings", [])
    ]
    validate_bindings(steps, bindings)
    return steps, bindings


def save(path: str | Path, steps: list[PipelineStep], bindings: list[Binding]) -> None:
    Path(path).write_text(json.dumps(to_dict(steps, bindings), indent=2) + "\n", encoding="utf-8")


def load(path: str | Path) -> tuple[list[PipelineStep], list[Binding]]:
    return from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
