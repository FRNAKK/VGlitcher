"""Main window: effect chain on the left, preview and playback in the middle, parameters and bindings on the right."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QThreadPool, Qt, QTimer
from PySide6.QtGui import QAction, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider,
    QSplitter, QVBoxLayout, QWidget,
)

from vglitcher.audio import FEATURES, LiveAnalyzer
from vglitcher.live import LiveInput, LiveUnavailable, list_input_devices
from vglitcher.playback import Playhead
from vglitcher.project import Project
from vglitcher.render import ANALYSIS_RATE, RenderSettings

from .param_panel import ParamPanel
from .workers import AnalyzeThread, PreviewBridge, PreviewTask, RenderThread

VIDEO_FILTER = "Video (*.mp4 *.mov *.mkv *.avi *.webm);;All files (*)"
AUDIO_FILTER = "Audio (*.wav *.mp3 *.flac *.m4a *.aac *.ogg);;All files (*)"
PRESET_FILTER = "VGlitcher preset (*.json)"
SCALES = (("Full resolution", 1.0), ("Half resolution", 0.5), ("Quarter resolution", 0.25))
PREVIEW_WIDTH = 640
LIVE_RATE = 44100


def _clock(seconds: float) -> str:
    minutes, rest = divmod(max(seconds, 0.0), 60)
    return f"{int(minutes):02d}:{rest:04.1f}"


class PreviewLabel(QLabel):
    """Shows the current frame, scaled to fit while keeping its aspect ratio."""

    def __init__(self) -> None:
        super().__init__("Open a video to start.")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._pixmap: QPixmap | None = None

    def set_frame(self, rgb) -> None:
        h, w, _ = rgb.shape
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(image)
        self._refresh()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        if self._pixmap is not None:
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                               Qt.TransformationMode.SmoothTransformation))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("VGlitcher")
        self.resize(1280, 800)
        self.project = Project()
        self._pool = QThreadPool.globalInstance()
        self._pool.setMaxThreadCount(1)
        self._render: RenderThread | None = None

        # Preview: one frame in flight at a time; the newest request waits in _pending_frame.
        self._preview_busy = False
        self._preview_bridge = PreviewBridge(self)
        self._preview_bridge.done.connect(self._on_preview_done)
        self._preview_bridge.failed.connect(self._on_preview_failed)
        self._pending_frame: int | None = None
        self._preview_started = 0.0

        # Playback.
        self._playhead: Playhead | None = None
        self._play_wanted = False
        self._analysis: AnalyzeThread | None = None
        self._after_analysis = None
        self._live_analyzer: LiveAnalyzer | None = None
        self._live_input: LiveInput | None = None
        self._live_started = 0.0
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(40)
        self._play_timer.timeout.connect(self._on_play_tick)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(lambda: self._request_preview())

        self._build_actions()
        self._build_layout()
        self._update_enabled()
        self.statusBar().showMessage("Open a video (Ctrl+O) to start.")

    # --- layout ----------------------------------------------------------

    def _build_actions(self) -> None:
        toolbar = self.addToolBar("Main")
        toolbar.setMovable(False)
        actions = [
            ("Open video…", QKeySequence.StandardKey.Open, self.open_video),
            ("Audio file…", None, self.choose_audio),
            ("Use video audio", None, self.clear_audio),
            (None, None, None),
            ("Load preset…", None, self.load_preset),
            ("Save preset…", QKeySequence.StandardKey.Save, self.save_preset),
            (None, None, None),
            ("Render…", "Ctrl+R", self.render_video),
        ]
        self._actions: dict[str, QAction] = {}
        for text, shortcut, slot in actions:
            if text is None:
                toolbar.addSeparator()
                continue
            action = QAction(text, self)
            if shortcut is not None:
                action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(slot)
            toolbar.addAction(action)
            self._actions[text] = action

    def _build_layout(self) -> None:
        # Left: the chain.
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("<b>Effect chain</b>"))
        add_row = QHBoxLayout()
        self.effect_box = QComboBox()
        for name, label in Project.effect_names():
            self.effect_box.addItem(label, name)
        self.add_button = QPushButton("Add")
        self.add_button.clicked.connect(self.add_effect)
        add_row.addWidget(self.effect_box, 1)
        add_row.addWidget(self.add_button)
        left_layout.addLayout(add_row)

        self.steps = QListWidget()
        self.steps.currentRowChanged.connect(self._select_step)
        self.steps.itemChanged.connect(self._step_checked)
        left_layout.addWidget(self.steps, 1)

        move_row = QHBoxLayout()
        self.up_button = QPushButton("Up")
        self.down_button = QPushButton("Down")
        self.remove_button = QPushButton("Remove")
        self.up_button.clicked.connect(lambda: self._move(-1))
        self.down_button.clicked.connect(lambda: self._move(1))
        self.remove_button.clicked.connect(self._remove)
        for button in (self.up_button, self.down_button, self.remove_button):
            move_row.addWidget(button)
        left_layout.addLayout(move_row)

        # Middle: preview and playback.
        middle = QWidget()
        middle_layout = QVBoxLayout(middle)
        self.preview = PreviewLabel()
        middle_layout.addWidget(self.preview, 1)

        transport = QHBoxLayout()
        self.play_button = QPushButton("▶ Play")
        self.play_button.setToolTip("Play the video with its audio; the effects follow the sound.")
        self.play_button.clicked.connect(self.toggle_play)
        self.live_button = QPushButton("● Live input")
        self.live_button.setCheckable(True)
        self.live_button.setToolTip("Drive the effects from an audio input (microphone, line-in) instead of the file.")
        self.live_button.toggled.connect(self.toggle_live)
        self.device_box = QComboBox()
        self.device_box.setToolTip("Audio input used in live mode")
        self._fill_devices()
        self.play_time = QLabel("00:00.0")
        transport.addWidget(self.play_button)
        transport.addWidget(self.live_button)
        transport.addWidget(self.device_box, 1)
        transport.addWidget(self.play_time)
        middle_layout.addLayout(transport)

        scrub = QHBoxLayout()
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.valueChanged.connect(self._on_slider_changed)
        self.frame_label = QLabel("–")
        scrub.addWidget(self.frame_slider, 1)
        scrub.addWidget(self.frame_label)
        middle_layout.addLayout(scrub)

        # Right: parameters and bindings.
        self.params = ParamPanel()
        self.params.changed.connect(lambda: self._schedule_preview())
        self.params.clear()
        right = QScrollArea()
        right.setWidgetResizable(True)
        right.setWidget(self.params)
        right.setMinimumWidth(360)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(middle)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([260, 620, 380])
        self.setCentralWidget(splitter)

        self.progress = QProgressBar()
        self.progress.setMaximumWidth(260)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)

    def _fill_devices(self) -> None:
        try:
            devices = list_input_devices()
        except LiveUnavailable as exc:
            self.live_button.setEnabled(False)
            self.live_button.setToolTip(str(exc))
            return
        for device in devices:
            self.device_box.addItem(device["name"], device["index"])
        if not devices:
            self.live_button.setEnabled(False)
            self.live_button.setToolTip("No audio input device found.")

    # --- state -----------------------------------------------------------

    def _update_enabled(self) -> None:
        has_video = self.project.input_path is not None
        busy = self._render is not None
        for action in self._actions.values():
            action.setEnabled(not busy)
        self.add_button.setEnabled(not busy)
        self.effect_box.setEnabled(not busy)
        self.steps.setEnabled(not busy)
        self.up_button.setEnabled(not busy)
        self.down_button.setEnabled(not busy)
        self.remove_button.setEnabled(not busy)
        self.params.setEnabled(not busy)
        self.frame_slider.setEnabled(has_video and not busy)
        self.play_button.setEnabled(has_video and not busy and self.live_button.isChecked() is False)
        self.live_button.setEnabled(has_video and not busy and self.live_button.isEnabled())
        self._actions["Render…"].setEnabled(has_video and not busy and bool(self.project.steps))
        self._actions["Use video audio"].setEnabled(not busy and self.project.audio_path is not None)

    def _refresh_steps(self, select: int | None = None) -> None:
        current = self.steps.currentRow() if select is None else select
        self.steps.blockSignals(True)
        self.steps.clear()
        for step in self.project.steps:
            item = QListWidgetItem(step.effect.label)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if step.enabled else Qt.CheckState.Unchecked)
            self.steps.addItem(item)
        self.steps.blockSignals(False)
        if 0 <= current < self.steps.count():
            self.steps.setCurrentRow(current)
        else:
            self.params.clear()
        self._update_enabled()

    def _select_step(self, row: int) -> None:
        if 0 <= row < len(self.project.steps):
            self.params.show_step(self.project, row)
        else:
            self.params.clear()

    def _step_checked(self, item: QListWidgetItem) -> None:
        row = self.steps.row(item)
        self.project.set_enabled(row, item.checkState() == Qt.CheckState.Checked)
        self._schedule_preview()

    # --- project actions -------------------------------------------------

    def open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open video", "", VIDEO_FILTER)
        if not path:
            return
        self._stop_all()
        try:
            info = self.project.open_video(path)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot open video", str(exc))
            return
        self._reset_playhead()
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, max(self.project.frame_count - 1, 0))
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        self._update_status(info)
        self._refresh_steps()
        self._schedule_preview()

    def choose_audio(self) -> None:
        if self.project.input_path is None:
            QMessageBox.information(self, "Open a video first", "Open a video before choosing the audio.")
            return
        path, _ = QFileDialog.getOpenFileName(self, "Audio that drives the effects", "", AUDIO_FILTER)
        if path:
            self._set_audio(path)

    def clear_audio(self) -> None:
        self._set_audio(None)

    def _set_audio(self, path: str | None) -> None:
        self._stop_all()
        self.project.set_audio(path)
        self._reset_playhead()
        self._update_status(self.project.info)
        self._schedule_preview()

    def add_effect(self) -> None:
        index = self.project.add_effect(self.effect_box.currentData())
        self._refresh_steps(select=index)
        self._schedule_preview()

    def _move(self, delta: int) -> None:
        row = self.steps.currentRow()
        if row < 0:
            return
        self._refresh_steps(select=self.project.move_step(row, delta))
        self._schedule_preview()

    def _remove(self) -> None:
        row = self.steps.currentRow()
        if row < 0:
            return
        self.project.remove_step(row)
        self._refresh_steps(select=min(row, len(self.project.steps) - 1))
        self._schedule_preview()

    def load_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load preset", "", PRESET_FILTER)
        if not path:
            return
        try:
            self.project.load_preset(path)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot load preset", str(exc))
            return
        self._refresh_steps(select=0 if self.project.steps else -1)
        self._schedule_preview()
        self.statusBar().showMessage(f"Loaded {Path(path).name}", 5000)

    def save_preset(self) -> None:
        if not self.project.steps:
            QMessageBox.information(self, "Nothing to save", "Add at least one effect first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save preset", "vglitcher-preset.json", PRESET_FILTER)
        if path:
            self.project.save_preset(path)
            self.statusBar().showMessage(f"Saved {Path(path).name}", 5000)

    def render_video(self) -> None:
        if self._render is not None:
            return
        self._stop_all()
        stem = Path(self.project.input_path).stem
        suggested = str(Path(self.project.input_path).with_name(f"{stem}_vglitcher.mp4"))
        path, _ = QFileDialog.getSaveFileName(self, "Render video", suggested, "MP4 video (*.mp4)")
        if not path:
            return
        labels = [label for label, _ in SCALES]
        label, ok = QInputDialog.getItem(self, "Render quality", "Resolution:", labels, 1, False)
        if not ok:
            return
        self._render = RenderThread(self.project, path, RenderSettings(scale=dict(SCALES)[label]))
        self._render.progress.connect(self._on_render_progress)
        self._render.succeeded.connect(lambda m: self.statusBar().showMessage(f"Render complete: {m}"))
        self._render.failed.connect(lambda m: QMessageBox.critical(self, "Render failed", m))
        self._render.finished.connect(self._on_render_finished)
        self.progress.setRange(0, 0)
        self.progress.setFormat("Rendering…")
        self.progress.show()
        self._update_enabled()
        self._render.start()

    def _on_render_progress(self, done: int, total: int) -> None:
        if total:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
            self.progress.setFormat(f"Rendering %p%  ({done}/{total})")
        else:
            self.progress.setRange(0, 0)

    def _on_render_finished(self) -> None:
        self._render = None
        self.progress.hide()
        self._update_enabled()

    # --- playback --------------------------------------------------------

    def toggle_play(self) -> None:
        if self._play_wanted:
            self._pause()
        else:
            self._play()

    def _play(self) -> None:
        if self.project.info is None or self.live_button.isChecked():
            return
        self._play_wanted = True
        self.play_button.setText("❚❚ Pause")
        if self._playhead is not None:
            self._start_playhead()
        elif self.project.audio_source is not None and self.project.cached_track() is None:
            self.statusBar().showMessage("Analysing audio…")
            self._ensure_analysis(then=self._build_playhead_and_play)
        else:
            self._build_playhead_and_play()

    def _build_playhead_and_play(self) -> None:
        if not self._play_wanted:
            return
        info = self.project.info
        samples = self.project.audio_samples() if self.project.audio_source else None
        if samples is not None:
            duration = len(samples) / float(ANALYSIS_RATE)
        else:
            duration = self.project.frame_count / info.fps
        self._playhead = Playhead(samples, ANALYSIS_RATE, duration)
        self._start_playhead()
        if samples is None:
            self.statusBar().showMessage("No audio: playing on the clock, bindings stay at zero.")

    def _start_playhead(self) -> None:
        self._playhead.seek(self.frame_slider.value() / self.project.info.fps)
        self._playhead.play()
        self._play_timer.start()

    def _pause(self) -> None:
        self._play_wanted = False
        if self._playhead is not None:
            self._playhead.pause()
        self._play_timer.stop()
        self.play_button.setText("▶ Play")

    def _reset_playhead(self) -> None:
        if self._playhead is not None:
            self._playhead.close()
            self._playhead = None

    def _on_play_tick(self) -> None:
        if self.project.info is None:
            return
        fps = self.project.info.fps
        count = max(self.project.frame_count, 1)
        if self._live_input is not None:
            frame = int((time.monotonic() - self._live_started) * fps) % count
            seconds = frame / fps
        elif self._playhead is not None:
            seconds = self._playhead.position()
            if self._playhead.ended():
                self._pause()
                return
            frame = min(int(seconds * fps), count - 1)
        else:
            return
        self.play_time.setText(_clock(seconds))
        if frame != self.frame_slider.value():
            self.frame_slider.blockSignals(True)
            self.frame_slider.setValue(frame)
            self.frame_slider.blockSignals(False)
            self.frame_label.setText(f"{frame + 1}/{count}")
            self._request_preview(frame)

    def toggle_live(self, checked: bool) -> None:
        if not checked:
            self._stop_live()
            return
        if self.project.info is None:
            self.live_button.setChecked(False)
            return
        if self._play_wanted:
            self._pause()
        self._live_analyzer = LiveAnalyzer(sample_rate=LIVE_RATE)
        self._live_input = LiveInput(self._live_analyzer, device=self.device_box.currentData())
        try:
            self._live_input.start()
        except LiveUnavailable as exc:
            self._live_input = None
            self._live_analyzer = None
            self.live_button.setChecked(False)
            QMessageBox.warning(self, "Live input", str(exc))
            return
        self._live_started = time.monotonic()
        self._play_timer.start()
        self.statusBar().showMessage("Live: the effects follow the input device.")
        self._update_enabled()

    def _stop_live(self) -> None:
        if self._live_input is not None:
            self._live_input.stop()
        self._live_input = None
        self._live_analyzer = None
        self._play_timer.stop()
        if self.live_button.isChecked():
            self.live_button.blockSignals(True)
            self.live_button.setChecked(False)
            self.live_button.blockSignals(False)
        self._update_enabled()

    def _stop_all(self) -> None:
        self._pause()
        self._stop_live()

    def _on_slider_changed(self, value: int) -> None:
        if self.project.info is None:
            return
        self.frame_label.setText(f"{value + 1}/{self.project.frame_count}")
        if self._playhead is not None and not self._playhead.playing:
            self._playhead.seek(value / self.project.info.fps)
        self._schedule_preview()

    # --- audio analysis --------------------------------------------------

    def _ensure_analysis(self, then=None) -> None:
        self._after_analysis = then
        if self._analysis is not None and self._analysis.isRunning():
            return
        self._analysis = AnalyzeThread(self.project)
        self._analysis.succeeded.connect(self._on_analysis_done)
        self._analysis.failed.connect(lambda m: self.statusBar().showMessage(f"Audio analysis failed: {m}", 10000))
        self._analysis.start()

    def _on_analysis_done(self) -> None:
        callback, self._after_analysis = self._after_analysis, None
        if callback is not None:
            callback()
        else:
            self._request_preview()

    # --- preview ---------------------------------------------------------

    def _schedule_preview(self) -> None:
        self._preview_timer.start()

    def _request_preview(self, index: int | None = None) -> None:
        if self.project.input_path is None or self._render is not None:
            return
        if index is None:
            index = self.frame_slider.value()
        if self._preview_busy:
            self._pending_frame = index
            return
        features = self._current_features(index)
        if features is None:
            return
        self._preview_busy = True
        self._preview_started = time.monotonic()
        steps, bindings = self.project.snapshot()
        task = PreviewTask(self._preview_bridge, (self.project.input_path, self.project.info, steps,
                                                  bindings, features, index, PREVIEW_WIDTH))
        self._pool.start(task)

    def _current_features(self, index: int) -> dict[str, float] | None:
        """Audio values for this frame. None means 'not ready yet, try again later'."""
        if self._live_analyzer is not None:
            return self._live_analyzer.snapshot()
        if self.project.audio_source is None:
            return {name: 0.0 for name in FEATURES}
        track = self.project.cached_track()
        if track is None:
            self._ensure_analysis()
            return {name: 0.0 for name in FEATURES}
        return track.at(index)

    def _after_preview(self) -> None:
        self._preview_busy = False
        if self._pending_frame is not None:
            index, self._pending_frame = self._pending_frame, None
            self._request_preview(index)

    def _on_preview_done(self, frame) -> None:
        ms = (time.monotonic() - self._preview_started) * 1000
        self.preview.set_frame(frame)
        self.statusBar().showMessage(f"Preview {ms:.0f} ms per frame", 3000)
        self._after_preview()

    def _on_preview_failed(self, message: str) -> None:
        self.statusBar().showMessage(f"Preview error: {message}", 10000)
        self._after_preview()

    def _update_status(self, info) -> None:
        if info is None:
            return
        audio = Path(self.project.audio_path).name if self.project.audio_path else (
            "video audio" if info.has_audio else "no audio")
        self.statusBar().showMessage(
            f"{Path(self.project.input_path).name}  ·  {info.width}x{info.height}  ·  "
            f"{info.fps:g} fps  ·  {self.project.frame_count} frames  ·  audio: {audio}"
        )
        self._update_enabled()

    def closeEvent(self, event) -> None:
        self._stop_all()
        self._reset_playhead()
        super().closeEvent(event)
