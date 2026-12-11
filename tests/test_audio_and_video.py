"""Audio analysis, live analyser and real ffmpeg round trips.

The video tests generate their own media with ffmpeg's test sources, so no fixtures
need to be stored in the repository.
"""

from __future__ import annotations

import subprocess

import numpy as np
import pytest

import vglitcher  # noqa: F401
from vglitcher.audio import FEATURES, LiveAnalyzer, analyze_samples
from vglitcher.chain import Binding, build_step
from vglitcher.cli import main
from vglitcher.render import RenderSettings, render
from vglitcher.video import VideoWriter, decode_audio, ffmpeg_path, probe, read_frames

SR = 22050


def tone(freq: float, seconds: float = 2.0, amp: float = 0.8) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_silence_produces_zero_features():
    track = analyze_samples(np.zeros(SR, np.float32), SR, fps=10)
    for name in FEATURES:
        assert float(track.data[name].max()) == 0.0


def test_low_tone_lights_sub_band_and_high_tone_lights_high_band():
    low = analyze_samples(tone(60), SR, fps=10)
    high = analyze_samples(tone(3000), SR, fps=10)
    mid_frame = len(low) // 2
    assert low.at(mid_frame)["sub"] > 0.9
    assert low.at(mid_frame)["high"] < 0.1
    assert high.at(mid_frame)["high"] > 0.9
    assert high.at(mid_frame)["sub"] < 0.1


def test_onsets_appear_at_impulses():
    samples = np.zeros(SR * 2, np.float32)
    impulse_times = [0.5, 1.2]
    for t in impulse_times:
        samples[int(t * SR):int(t * SR) + 200] = 0.9
    track = analyze_samples(samples, SR, fps=20)
    onset = track.data["onset"]
    for t in impulse_times:
        frame = int(round(t * 20))
        assert onset[frame - 1:frame + 2].max() > 0.5
    quiet_frame = int(round(0.9 * 20))
    assert onset[quiet_frame] < 0.1


def test_frame_lookup_clamps_out_of_range_indices():
    track = analyze_samples(tone(100, seconds=1), SR, fps=10)
    assert track.at(-5) == track.at(0)
    assert track.at(10_000) == track.at(len(track) - 1)


def test_live_analyzer_reacts_to_streamed_chunks():
    live = LiveAnalyzer(sample_rate=SR)
    samples = tone(60, seconds=1.0)
    # Feed the signal in 512-sample blocks like an audio callback would.
    readings = []
    for start in range(0, len(samples), 512):
        live.feed(samples[start:start + 512])
        readings.append(live.snapshot())
    final = readings[-1]
    assert final["sub"] > 0.5
    assert final["high"] < 0.2
    assert set(final) == set(FEATURES)


def test_live_analyzer_silence_stays_near_zero():
    live = LiveAnalyzer(sample_rate=SR)
    live.feed(np.zeros(4096, np.float32))
    values = live.snapshot()
    assert all(v < 0.05 for v in values.values())


@pytest.fixture(scope="module")
def sample_media(tmp_path_factory):
    """A 1 s clip of a moving test pattern with a 220 Hz tone as its audio track."""
    folder = tmp_path_factory.mktemp("media")
    path = folder / "clip.mp4"
    cmd = [
        ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=1",
        "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=44100:duration=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    silent = folder / "silent.mp4"
    subprocess.run(
        [
            ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(silent),
        ],
        check=True,
        capture_output=True,
    )
    return path, silent


def test_probe_reads_size_fps_and_audio(sample_media):
    path, silent = sample_media
    info = probe(path)
    assert (info.width, info.height) == (160, 120)
    assert info.fps == pytest.approx(10, abs=0.01)
    assert info.has_audio
    assert not probe(silent).has_audio


def test_decode_audio_gives_mono_float_samples(sample_media):
    path, _ = sample_media
    samples = decode_audio(path, sample_rate=22050)
    assert samples.dtype == np.float32
    assert abs(len(samples) - 22050) < 2000
    # ffmpeg's sine source defaults to amplitude 1/8, so the decoded peak sits near 0.1-0.2.
    assert float(np.abs(samples).max()) > 0.1


def test_read_frames_yields_the_requested_size(sample_media):
    path, _ = sample_media
    frames = list(read_frames(path, 80, 60))
    assert len(frames) == 10
    assert frames[0].shape == (60, 80, 3)
    assert frames[0].dtype == np.uint8


def test_writer_roundtrip_keeps_dimensions_and_frame_count(tmp_path):
    out = tmp_path / "roundtrip.mp4"
    with VideoWriter(out, 64, 48, 10) as writer:
        for i in range(5):
            writer.write(np.full((48, 64, 3), i * 40, np.uint8))
    info = probe(out)
    assert (info.width, info.height) == (64, 48)
    assert len(list(read_frames(out, 64, 48))) == 5


def test_writer_rejects_wrong_frame_shape(tmp_path):
    with VideoWriter(tmp_path / "bad.mp4", 32, 32, 10) as writer:
        with pytest.raises(ValueError):
            writer.write(np.zeros((16, 16, 3), np.uint8))


def test_render_with_audio_binding_produces_video_with_audio(sample_media, tmp_path):
    path, _ = sample_media
    steps = [build_step("rgb_shift")]
    bindings = [Binding(0, "r_dx", "rms", 0.8)]
    out = tmp_path / "rendered.mp4"
    report = render(path, out, steps, bindings, RenderSettings(scale=0.5))
    assert report.frames == 10
    assert (report.width, report.height) == (80, 60)
    info = probe(out)
    assert info.has_audio
    assert len(list(read_frames(out, 80, 60))) == 10


def test_render_without_audio_source_refuses_bindings(sample_media, tmp_path):
    _, silent = sample_media
    steps = [build_step("rgb_shift")]
    with pytest.raises(ValueError, match="audio"):
        render(silent, tmp_path / "x.mp4", steps, [Binding(0, "r_dx", "rms", 0.5)])


def test_render_accepts_external_audio_file(sample_media, tmp_path):
    path, silent = sample_media
    steps = [build_step("rgb_shift")]
    out = tmp_path / "external.mp4"
    report = render(
        silent,
        out,
        steps,
        [Binding(0, "b_dx", "high", 0.5)],
        RenderSettings(scale=0.5, audio=path),
    )
    assert report.audio_source == str(path)
    assert probe(out).has_audio


def test_cli_effects_and_render_errors(sample_media, tmp_path, capsys):
    path, _ = sample_media
    assert main(["effects"]) == 0
    assert "rgb_shift" in capsys.readouterr().out
    # No steps given: a usage error, not a crash.
    assert main(["render", str(path), "-o", str(tmp_path / "n.mp4")]) == 2
    # A binding without a matching step is refused before any work is done.
    assert main(["render", str(path), "-o", str(tmp_path / "n.mp4"), "-e", "glow", "-b", "3:radius:rms:0.5"]) == 2
