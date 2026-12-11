"""Background work for the window: frame previews and renders run off the UI thread."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QObject, QRunnable, QThread, Signal

from vglitcher.audio import FeatureTrack
from vglitcher.project import preview_frame_for
from vglitcher.render import RenderSettings, render
from vglitcher.video import VideoInfo


class PreviewSignals(QObject):
    done = Signal(int, object)  # generation, RGB array
    failed = Signal(int, str)


class PreviewTask(QRunnable):
    """Renders one preview frame. Skips the work if a newer request has been made since."""

    def __init__(self, generation: int, is_current: Callable[[int], bool], args: tuple) -> None:
        super().__init__()
        self.generation = generation
        self._is_current = is_current
        self._args = args
        self.signals = PreviewSignals()

    def run(self) -> None:
        if not self._is_current(self.generation):
            return
        try:
            # The audio analysis runs here too, so a long file never blocks the window.
            path, info, steps, bindings, track_getter, index, width = self._args
            frame = preview_frame_for(path, info, steps, bindings, track_getter(), index, width)
        except Exception as exc:  # shown in the status bar, not raised on the worker thread
            self.signals.failed.emit(self.generation, str(exc))
            return
        self.signals.done.emit(self.generation, frame)


class RenderThread(QThread):
    progress = Signal(int, int)
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, project, output: str, settings: RenderSettings) -> None:
        super().__init__()
        self._project = project
        self._output = output
        self._settings = settings

    def run(self) -> None:
        try:
            report = self._project.render_to(
                self._output,
                self._settings,
                progress=lambda done, total: self.progress.emit(done, total or 0),
            )
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.succeeded.emit(f"{report.frames} frames saved to {self._output}")
