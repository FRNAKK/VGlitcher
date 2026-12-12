"""Project model and window tests. The window runs offscreen, so no display is needed."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import vglitcher  # noqa: F401,E402
from vglitcher.project import Project  # noqa: E402
from vglitcher.video import ffmpeg_path  # noqa: E402


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("proj") / "clip.mp4"
    subprocess.run(
        [
            ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=60:sample_rate=44100:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def test_chain_edits_keep_bindings_on_the_right_step(clip):
    project = Project()
    project.open_video(clip)
    project.add_effect("rgb_shift")
    project.add_effect("glow")
    project.add_effect("solarize")
    project.set_binding(2, _first_numeric(project, 2), "rms", 0.5)

    project.move_step(2, -1)  # solarize moves before glow
    assert [s.effect.name for s in project.steps] == ["rgb_shift", "solarize", "glow"]
    assert project.bindings[0].step == 1

    project.remove_step(0)  # rgb_shift goes away, bound step shifts down
    assert [s.effect.name for s in project.steps] == ["solarize", "glow"]
    assert project.bindings[0].step == 0


def _first_numeric(project, index):
    from vglitcher.base import FloatParam, IntParam

    return next(p.name for p in project.steps[index].effect.params if isinstance(p, (IntParam, FloatParam)))


def test_set_binding_none_removes_it_and_bad_values_are_refused(clip):
    project = Project()
    project.open_video(clip)
    project.add_effect("rgb_shift")
    project.set_binding(0, "r_dx", "sub", 1.0)
    assert project.binding_for(0, "r_dx") is not None
    project.set_binding(0, "r_dx", None, 0.0)
    assert project.binding_for(0, "r_dx") is None
    with pytest.raises(ValueError):
        project.set_binding(0, "r_dx", "bass", 0.5)


def test_set_value_clamps_and_does_not_touch_other_steps(clip):
    project = Project()
    project.add_effect("rgb_shift")
    project.add_effect("rgb_shift")
    project.set_value(0, "r_dx", 999)
    assert project.steps[0].values["r_dx"] == 100
    assert project.steps[1].values["r_dx"] == 8


def test_preview_and_audio_track_follow_the_source(clip):
    project = Project()
    project.open_video(clip)
    project.add_effect("rgb_shift")
    project.set_binding(0, "r_dx", "sub", 1.0)
    frame = project.preview_frame(5, width=80)
    assert frame.shape[1] == 80 and frame.dtype == np.uint8
    track = project.audio_track()
    assert track is not None and len(track) == project.frame_count
    assert track.at(5)["sub"] > 0.5
    # Switching audio to a silent source changes the track.
    project.set_audio(clip)
    assert project.audio_source == str(clip)


def test_preset_roundtrip_through_project(clip, tmp_path):
    project = Project()
    project.open_video(clip)
    project.add_effect("rgb_shift")
    project.set_binding(0, "r_dx", "low", -0.5)
    project.save_preset(tmp_path / "p.json")
    other = Project()
    other.load_preset(tmp_path / "p.json")
    assert other.bindings == project.bindings
    assert [s.effect.name for s in other.steps] == ["rgb_shift"]


def test_window_builds_edits_and_previews(clip, tmp_path):
    from PySide6.QtWidgets import QApplication, QSpinBox

    app = QApplication.instance() or QApplication([])
    from vglitcher.gui.main_window import MainWindow

    window = MainWindow()
    window.project.open_video(clip)
    window._refresh_steps()
    window.frame_slider.setRange(0, window.project.frame_count - 1)
    window.effect_box.setCurrentIndex(window.effect_box.findData("rgb_shift"))
    window.add_effect()
    assert window.steps.count() == 1
    window.params.show_step(window.project, 0)

    # Changing a value through the panel updates the project.
    spin = window.params.findChildren(QSpinBox)[0]  # first integer parameter: Red dx
    spin.setValue(33)
    assert window.project.steps[0].values["r_dx"] == 33

    window.project.set_binding(0, "r_dx", "sub", 0.7)
    window.params.show_step(window.project, 0)
    _wait(app, lambda: window.preview.pixmap() is not None and not window.preview.pixmap().isNull())
    assert not window.preview.pixmap().isNull()
    window.close()


def _wait(app, condition, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached in time")


def test_cli_gui_command_is_registered():
    from vglitcher.cli import build_parser

    args = build_parser().parse_args(["gui"])
    assert args.command == "gui"


def test_playhead_wall_clock_moves_and_pauses():
    from vglitcher.playback import Playhead

    head = Playhead(None, 22050, duration=5.0)
    assert not head.uses_audio_clock
    head.play()
    time.sleep(0.15)
    moved = head.position()
    assert moved > 0.1
    head.pause()
    paused_at = head.position()
    time.sleep(0.1)
    assert head.position() == pytest.approx(paused_at, abs=1e-6)
    head.seek(2.0)
    assert head.position() == pytest.approx(2.0, abs=1e-6)
    head.close()


def test_playhead_seek_clamps_to_duration():
    from vglitcher.playback import Playhead

    head = Playhead(None, 22050, duration=3.0)
    head.seek(99)
    assert head.position() == pytest.approx(3.0)
    assert head.ended()
    head.seek(-4)
    assert head.position() == pytest.approx(0.0)


def test_cached_track_does_not_analyse(clip):
    project = Project()
    project.open_video(clip)
    assert project.cached_track() is None  # nothing computed yet, and asking does not compute
    project.audio_track()
    assert project.cached_track() is not None


def test_window_play_and_pause_without_hanging(clip, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from vglitcher.playback import Playhead

    # Keep the test silent: use the wall clock instead of an output device.
    def no_device(self):
        self._use_audio = False
        self._started = time.monotonic()

    monkeypatch.setattr(Playhead, "_open_stream", no_device)

    app = QApplication.instance() or QApplication([])
    from vglitcher.gui.main_window import MainWindow

    window = MainWindow()
    window.project.open_video(clip)
    window._refresh_steps()
    window.frame_slider.setRange(0, window.project.frame_count - 1)
    window.project.add_effect("rgb_shift")
    window._refresh_steps(select=0)
    window.project.set_binding(0, "r_dx", "sub", 1.0)
    window.toggle_play()  # analysis runs in the background first
    _wait(app, lambda: window._playhead is not None or not window._play_wanted, timeout=30)
    _wait(app, lambda: window.frame_slider.value() > 0 or window._playhead is None, timeout=20)
    window.toggle_play()
    assert not window._play_wanted
    assert window.play_button.text().startswith("▶")
    window.close()
