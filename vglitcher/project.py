"""A VGlitcher project: input video, audio source, effect chain and bindings.

This is the model behind the window. It has no Qt dependency, so every edit the
interface makes can be tested without a display.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from vglitcher import preset as preset_io
from vglitcher.audio import FEATURES, FeatureTrack, analyze_samples
from vglitcher.chain import Binding, build_step, coerce_value, find_param, validate_bindings
from vglitcher.pipeline import PipelineStep
from vglitcher.registry import all_effects
from vglitcher.render import ANALYSIS_RATE, RenderSettings, apply_chain, render
from vglitcher.video import VideoInfo, decode_audio, probe, read_frame_at


def preview_frame_for(
    input_path: str,
    info: VideoInfo,
    steps: Sequence[PipelineStep],
    bindings: Sequence[Binding],
    features: dict[str, float] | None,
    index: int,
    width: int = 640,
) -> np.ndarray:
    """Frame ``index`` with the chain applied, as RGB uint8 ``width`` pixels wide.

    ``features`` are the audio values for this frame (zeros when None). Plain arguments
    instead of a Project let a worker thread run it on a snapshot while the UI keeps editing.
    """
    index = min(max(int(index), 0), max((info.frame_count or 1) - 1, 0))
    width = max(2, width // 2 * 2)
    height = max(2, int(round(info.height * width / info.width)) // 2 * 2)
    rgb = read_frame_at(input_path, index, info.fps, width, height)
    if not steps:
        return rgb
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = 255
    features = features if features is not None else {name: 0.0 for name in FEATURES}
    out = apply_chain(rgba, steps, bindings, features)
    return np.ascontiguousarray(out[..., :3])


class Project:
    def __init__(self) -> None:
        self.input_path: str | None = None
        self.info: VideoInfo | None = None
        # External audio that drives the bindings. None: the video's own track.
        self.audio_path: str | None = None
        self.steps: list[PipelineStep] = []
        self.bindings: list[Binding] = []
        self._track: FeatureTrack | None = None
        self._track_key: tuple | None = None
        self._samples: np.ndarray | None = None
        self._samples_key: tuple | None = None
        self._track_lock = threading.RLock()

    # --- input -----------------------------------------------------------

    def open_video(self, path: str | Path) -> VideoInfo:
        info = probe(path)
        self.input_path = str(path)
        self.info = info
        with self._track_lock:
            self._track = None
        return info

    def set_audio(self, path: str | Path | None) -> None:
        self.audio_path = None if path is None else str(path)
        with self._track_lock:
            self._track = None

    @property
    def audio_source(self) -> str | None:
        if self.audio_path:
            return self.audio_path
        if self.info is not None and self.info.has_audio:
            return self.input_path
        return None

    @property
    def frame_count(self) -> int:
        if self.info is None:
            return 0
        return self.info.frame_count or 0

    # --- chain -----------------------------------------------------------

    def add_effect(self, name: str) -> int:
        self.steps.append(build_step(name))
        return len(self.steps) - 1

    def remove_step(self, index: int) -> None:
        del self.steps[index]
        self.bindings = [
            replace(b, step=b.step - 1) if b.step > index else b
            for b in self.bindings
            if b.step != index
        ]

    def move_step(self, index: int, delta: int) -> int:
        target = index + delta
        if not 0 <= target < len(self.steps):
            return index
        self.steps[index], self.steps[target] = self.steps[target], self.steps[index]

        def remap(step: int) -> int:
            if step == index:
                return target
            if step == target:
                return index
            return step

        self.bindings = [replace(b, step=remap(b.step)) for b in self.bindings]
        return target

    def set_enabled(self, index: int, enabled: bool) -> None:
        self.steps[index].enabled = enabled

    def set_value(self, index: int, key: str, value: Any) -> None:
        step = self.steps[index]
        param = find_param(step.effect, key)
        # A new dict, never an in-place edit, so copies taken for a preview stay correct.
        step.values = {**step.values, key: coerce_value(param, value)}

    def binding_for(self, index: int, param: str) -> Binding | None:
        return next((b for b in self.bindings if b.step == index and b.param == param), None)

    def set_binding(self, index: int, param: str, source: str | None, amount: float) -> None:
        """Create, change or (with source None) remove the binding for one parameter."""
        self.bindings = [b for b in self.bindings if not (b.step == index and b.param == param)]
        if source is not None:
            binding = Binding(step=index, param=param, source=source, amount=float(amount))
            validate_bindings(self.steps, [binding])
            self.bindings.append(binding)

    def snapshot(self) -> tuple[list[PipelineStep], list[Binding]]:
        """Copies of the chain and bindings that stay valid while the project keeps changing."""
        return [replace(step, values=dict(step.values), mask=dict(step.mask)) for step in self.steps], list(self.bindings)

    @staticmethod
    def effect_names() -> list[tuple[str, str]]:
        """(name, label) pairs for every registered effect, sorted by label."""
        return [(effect.name, effect.label) for effect in all_effects()]

    # --- audio analysis -------------------------------------------------

    def audio_samples(self) -> np.ndarray | None:
        """Mono samples of the audio source at the analysis rate, decoded once and cached."""
        source = self.audio_source
        if source is None:
            return None
        with self._track_lock:
            if self._samples is None or self._samples_key != source:
                self._samples = decode_audio(source, sample_rate=ANALYSIS_RATE)
                self._samples_key = source
            return self._samples

    def audio_track(self) -> FeatureTrack | None:
        """Per-frame audio features for the current audio source, cached until it changes."""
        if self.audio_source is None or self.info is None:
            return None
        key = (self.audio_source, self.info.fps, self.frame_count)
        with self._track_lock:
            if self._track is None or self._track_key != key:
                samples = self.audio_samples()
                self._track = analyze_samples(samples, ANALYSIS_RATE, self.info.fps, self.frame_count or None)
                self._track_key = key
            return self._track

    def cached_track(self) -> FeatureTrack | None:
        """The audio track if it is already computed, else None. Never blocks on analysis."""
        if self.audio_source is None or self.info is None:
            return None
        key = (self.audio_source, self.info.fps, self.frame_count)
        with self._track_lock:
            return self._track if self._track is not None and self._track_key == key else None

    # --- preview and render ----------------------------------------------

    def preview_frame(self, index: int, width: int = 640) -> np.ndarray:
        if self.info is None or self.input_path is None:
            raise ValueError("open a video first")
        steps, bindings = self.snapshot()
        track = self.audio_track()
        features = track.at(index) if track is not None else None
        return preview_frame_for(self.input_path, self.info, steps, bindings, features, index, width)

    def render_to(self, output: str | Path, settings: RenderSettings, progress=None):
        if self.input_path is None:
            raise ValueError("open a video first")
        return render(
            self.input_path,
            output,
            self.steps,
            self.bindings,
            replace(settings, audio=self.audio_path),
            progress=progress,
        )

    # --- presets ---------------------------------------------------------

    def save_preset(self, path: str | Path) -> None:
        preset_io.save(path, self.steps, self.bindings)

    def load_preset(self, path: str | Path) -> None:
        steps, bindings = preset_io.load(path)
        validate_bindings(steps, bindings)
        self.steps = steps
        self.bindings = bindings
