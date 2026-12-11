"""Render a video through an effect chain, with optional audio-driven parameters."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from vglitcher.audio import FEATURES, FeatureTrack, analyze_samples
from vglitcher.chain import Binding, resolve_values, validate_bindings
from vglitcher.mask import apply_mix
from vglitcher.pipeline import PipelineStep
from vglitcher.video import VideoWriter, decode_audio, probe, read_frames

ANALYSIS_RATE = 22050


@dataclass(frozen=True)
class RenderSettings:
    scale: float = 1.0
    fps: float | None = None
    max_frames: int | None = None
    crf: int = 18
    encoder_preset: str = "medium"
    # Audio that drives the bindings and is muxed into the output.
    # None: use the input's own audio track when it has one.
    audio: str | Path | None = None
    # Keep the audio track in the output at all.
    keep_audio: bool = True


@dataclass(frozen=True)
class RenderReport:
    frames: int
    width: int
    height: int
    fps: float
    audio_source: str | None
    seconds: float


ProgressFn = Callable[[int, int | None], None]


def _even(value: float) -> int:
    return max(2, int(round(value)) // 2 * 2)


def _to_rgba(frame_rgb: np.ndarray) -> np.ndarray:
    h, w, _ = frame_rgb.shape
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., :3] = frame_rgb
    out[..., 3] = 255
    return out


def apply_chain(
    image: np.ndarray,
    steps: Sequence[PipelineStep],
    bindings: Sequence[Binding],
    features: dict[str, float],
) -> np.ndarray:
    """Run one RGBA frame through every enabled step with this frame's values."""
    values_per_step = resolve_values(steps, bindings, features)
    out = image
    for step, values in zip(steps, values_per_step):
        if not step.enabled:
            continue
        out = apply_mix(out, step.effect.apply(out, values), step.mask)
    return out


def audio_features_for(
    audio_path: str | Path,
    fps: float,
    n_frames: int | None,
) -> FeatureTrack:
    samples = decode_audio(audio_path, sample_rate=ANALYSIS_RATE)
    return analyze_samples(samples, ANALYSIS_RATE, fps, n_frames)


def render(
    input_path: str | Path,
    output_path: str | Path,
    steps: Sequence[PipelineStep],
    bindings: Sequence[Binding],
    settings: RenderSettings = RenderSettings(),
    progress: ProgressFn | None = None,
) -> RenderReport:
    if not steps:
        raise ValueError("the chain is empty: add at least one effect")
    validate_bindings(steps, bindings)
    if settings.scale <= 0:
        raise ValueError("scale must be positive")

    started = time.monotonic()
    info = probe(input_path)
    width = _even(info.width * settings.scale)
    height = _even(info.height * settings.scale)
    fps = settings.fps or info.fps

    total = info.frame_count
    if settings.max_frames is not None:
        total = settings.max_frames if total is None else min(total, settings.max_frames)

    # The same audio drives the bindings and (unless disabled) ends up in the output.
    audio_source: str | None = None
    if settings.audio is not None:
        audio_source = str(settings.audio)
    elif info.has_audio:
        audio_source = str(input_path)
    if bindings and audio_source is None:
        raise ValueError("the chain uses audio bindings, but there is no audio source (add --audio FILE)")

    track: FeatureTrack | None = None
    if bindings:
        track = audio_features_for(audio_source, fps, total)

    mux_audio = audio_source if settings.keep_audio else None

    frames = 0
    with VideoWriter(
        output_path,
        width,
        height,
        fps,
        audio_source=mux_audio,
        crf=settings.crf,
        preset=settings.encoder_preset,
    ) as writer:
        for frame_rgb in read_frames(
            input_path,
            width,
            height,
            max_frames=total,
            fps=settings.fps,
        ):
            features = track.at(frames) if track is not None else {name: 0.0 for name in FEATURES}
            out = apply_chain(_to_rgba(frame_rgb), steps, bindings, features)
            writer.write(np.ascontiguousarray(out[..., :3]))
            frames += 1
            if progress is not None:
                progress(frames, total)

    return RenderReport(
        frames=frames,
        width=width,
        height=height,
        fps=fps,
        audio_source=audio_source,
        seconds=time.monotonic() - started,
    )
