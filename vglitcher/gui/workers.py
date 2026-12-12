"""Background work for the window: frame previews, audio analysis and renders run off the UI thread."""

from __future__ import annotations

from PySide6.QtCore import QObject, QRunnable, QThread, Signal

from vglitcher.project import preview_frame_for
from vglitcher.render import RenderSettings


class PreviewBridge(QObject):
    """Carries preview results from the worker thread to the window. Owned by the window,
    so it outlives every task: signals are queued to the UI thread."""

    done = Signal(object)  # RGB array
    failed = Signal(str)


class PreviewTask(QRunnable):
    """Renders one preview frame from a snapshot of the project."""

    def __init__(self, bridge: PreviewBridge, args: tuple) -> None:
        super().__init__()
        self._bridge = bridge
        self._args = args

    def run(self) -> None:
        try:
            frame = preview_frame_for(*self._args)
        except Exception as exc:  # reported in the status bar, not raised on the worker thread
            self._emit(self._bridge.failed, str(exc))
            return
        self._emit(self._bridge.done, frame)

    @staticmethod
    def _emit(signal, value) -> None:
        try:
            signal.emit(value)
        except RuntimeError:
            pass  # the window was closed while this frame was rendering


class AnalyzeThread(QThread):
    """Decodes the audio and computes the per-frame features, so long files never block the window."""

    succeeded = Signal()
    failed = Signal(str)

    def __init__(self, project) -> None:
        super().__init__()
        self._project = project

    def run(self) -> None:
        try:
            self._project.audio_track()
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.succeeded.emit()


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
