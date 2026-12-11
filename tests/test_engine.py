"""Unit tests for the effect engine, chains and bindings (no ffmpeg needed)."""

from __future__ import annotations

import numpy as np
import pytest

import vglitcher  # noqa: F401  (registers the effects)
from vglitcher import preset as preset_io
from vglitcher.base import BoolParam, EFFECT_CATEGORIES, EnumParam, FloatParam, IntParam
from vglitcher.chain import Binding, build_step, parse_binding, parse_effect_spec, resolve_values, validate_bindings
from vglitcher.mask import apply_mix
from vglitcher.registry import all_effects
from vglitcher.render import apply_chain


def test_every_effect_is_documented_and_categorised():
    effects = all_effects()
    assert len(effects) >= 40
    for effect in effects:
        assert effect.description, effect.name
        assert effect.category in EFFECT_CATEGORIES, effect.name
        for param in effect.params:
            assert param.help, f"{effect.name}.{param.name} has no help text"


@pytest.mark.parametrize("effect_cls", all_effects(), ids=lambda c: c.name)
def test_every_effect_runs_on_a_small_rgba_frame(effect_cls):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(48, 64, 4), dtype=np.uint8)
    image[..., 3] = 255
    out = effect_cls().apply(image, effect_cls().default_values())
    assert out.shape == image.shape
    assert out.dtype == np.uint8


def test_parse_effect_spec_reads_values():
    name, overrides = parse_effect_spec("rgb_shift:r_dx=20, b_dx=-20")
    assert name == "rgb_shift"
    assert overrides == {"r_dx": "20", "b_dx": "-20"}


def test_parse_effect_spec_without_values():
    assert parse_effect_spec("glow") == ("glow", {})


def test_parse_effect_spec_rejects_missing_name_and_bad_pairs():
    with pytest.raises(ValueError):
        parse_effect_spec(":r_dx=1")
    with pytest.raises(ValueError):
        parse_effect_spec("rgb_shift:r_dx")


def test_build_step_coerces_values_to_parameter_types_and_ranges():
    step = build_step("rgb_shift", {"r_dx": "500", "r_dy": "3.6"})
    assert step.values["r_dx"] == 100  # clamped to the IntParam max
    assert step.values["r_dy"] == 4  # rounded to int
    with pytest.raises(KeyError):
        build_step("rgb_shift", {"nope": "1"})


def test_build_step_rejects_bad_enum_and_bool():
    enum_effect = next(e for e in all_effects() if any(isinstance(p, EnumParam) for p in e.params))
    enum_param = next(p for p in enum_effect.params if isinstance(p, EnumParam))
    with pytest.raises(ValueError):
        build_step(enum_effect.name, {enum_param.name: "definitely-not-an-option"})
    bool_effect = next((e for e in all_effects() if any(isinstance(p, BoolParam) for p in e.params)), None)
    if bool_effect is not None:
        bool_param = next(p for p in bool_effect.params if isinstance(p, BoolParam))
        with pytest.raises(ValueError):
            build_step(bool_effect.name, {bool_param.name: "maybe"})


def test_parse_binding_and_validation_errors():
    binding = parse_binding("0:r_dx:low:0.8")
    assert binding == Binding(step=0, param="r_dx", source="low", amount=0.8)
    with pytest.raises(ValueError):
        parse_binding("0:r_dx:low")
    with pytest.raises(ValueError):
        Binding(step=0, param="r_dx", source="bass", amount=0.5)
    with pytest.raises(ValueError):
        Binding(step=0, param="r_dx", source="low", amount=1.5)


def test_validate_bindings_rejects_unknown_step_and_non_numeric_param():
    steps = [build_step("rgb_shift")]
    validate_bindings(steps, [Binding(0, "r_dx", "rms", 1.0)])
    with pytest.raises(ValueError):
        validate_bindings(steps, [Binding(3, "r_dx", "rms", 1.0)])
    with pytest.raises(KeyError):
        validate_bindings(steps, [Binding(0, "missing", "rms", 1.0)])
    enum_effect = next(e for e in all_effects() if any(isinstance(p, EnumParam) for p in e.params))
    enum_param = next(p for p in enum_effect.params if isinstance(p, EnumParam))
    with pytest.raises(ValueError):
        validate_bindings([build_step(enum_effect.name)], [Binding(0, enum_param.name, "rms", 0.5)])


def test_resolve_values_moves_parameter_with_the_feature_and_clamps():
    steps = [build_step("rgb_shift", {"r_dx": "0"})]
    param = next(p for p in steps[0].effect.params if p.name == "r_dx")
    span = param.max - param.min
    stored_before = dict(steps[0].values)

    quiet = resolve_values(steps, [Binding(0, "r_dx", "low", 0.5)], {"low": 0.0})[0]
    half = resolve_values(steps, [Binding(0, "r_dx", "low", 0.5)], {"low": 1.0})[0]
    assert quiet["r_dx"] == 0
    assert half["r_dx"] == round(0.5 * span)
    # Negative amounts push the other way and clamp at the minimum.
    down = resolve_values(steps, [Binding(0, "r_dx", "low", -1.0)], {"low": 1.0})[0]
    assert down["r_dx"] == param.min
    # The stored values are never touched.
    assert steps[0].values == stored_before


def test_apply_chain_respects_disabled_steps():
    image = np.zeros((16, 16, 4), dtype=np.uint8)
    image[..., 3] = 255
    image[:, :8, 0] = 200
    steps = [build_step("rgb_shift", {"r_dx": "5"})]
    steps[0].enabled = False
    out = apply_chain(image, steps, [], {})
    assert np.array_equal(out, image)


def test_mask_with_zero_amount_keeps_original():
    original = np.full((8, 8, 4), 30, dtype=np.uint8)
    result = np.full((8, 8, 4), 200, dtype=np.uint8)
    mixed = apply_mix(original, result, {"amount": 0.0, "shape": "none", "blend": "normal"})
    assert np.array_equal(mixed, original)


def test_preset_roundtrip_keeps_steps_and_bindings(tmp_path):
    steps = [build_step("rgb_shift", {"r_dx": "12"}), build_step("glow")]
    steps[1].enabled = False
    bindings = [Binding(0, "b_dx", "high", -0.4)]
    path = tmp_path / "chain.json"
    preset_io.save(path, steps, bindings)

    loaded_steps, loaded_bindings = preset_io.load(path)
    assert [s.effect.name for s in loaded_steps] == ["rgb_shift", "glow"]
    assert loaded_steps[0].values["r_dx"] == 12
    assert loaded_steps[1].enabled is False
    assert loaded_bindings == bindings


def test_preset_rejects_foreign_files():
    with pytest.raises(ValueError):
        preset_io.from_dict({"format": "something-else", "version": 1})
    with pytest.raises(ValueError):
        preset_io.from_dict({"format": "vglitcher-preset", "version": 99})


def test_float_and_int_params_have_sane_ranges():
    for effect in all_effects():
        for param in effect.params:
            if isinstance(param, (IntParam, FloatParam)):
                assert param.min <= param.default <= param.max, f"{effect.name}.{param.name}"
