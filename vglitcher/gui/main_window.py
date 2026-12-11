"""Main window: effect chain on the left, preview in the middle, parameters and bindings on the right."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThreadPool, Qt, QTimer
from PySide6.QtGui import QAction, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSplitter,
    QVBoxLayout, QWidget,
)

from vglitcher.project import Project
from vglitcher.render import RenderSettings

from .param_panel import ParamPanel
from .workers import PreviewTask, RenderThread

VIDEO_FILTER = "Video (*.mp4 *.mov *.mkv *.avi *.webm);;All files (*)"
AUDIO_FILTER = "Audio (*.wav *.mp3 *.flac *.m4a *.aac *.ogg);;All files (*)"
PRESET_FILTER = "VGlitcher preset (*.json)"
SCALES = (("Full resolution", 1.0), ("Half resolution", 0.5), ("Quarter resolution", 0.25))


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
        self.resize(1280, 760)
        self.project = Project()
        self._preview_generation = 0
        self._render: RenderThread | None = None
        self._pool = QThreadPool.globalInstance()
        self._pool.setMaxThreadCount(1)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(self._request_preview)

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

        # Middle: preview.
        middle = QWidget()
        middle_layout = QVBoxLayout(middle)
        self.preview = PreviewLabel()
        middle_layout.addWidget(self.preview, 1)
        scrub = QHBoxLayout()
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.valueChanged.connect(self._schedule_preview)
        self.frame_label = QLabel("–")
        scrub.addWidget(self.frame_slider, 1)
        scrub.addWidget(self.frame_label)
        middle_layout.addLayout(scrub)

        # Right: parameters and bindings.
        self.params = ParamPanel()
        self.params.changed.connect(self._schedule_preview)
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

    # --- actions ---------------------------------------------------------

    def open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open video", "", VIDEO_FILTER)
        if not path:
            return
        try:
            info = self.project.open_video(path)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot open video", str(exc))
            return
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
            self.project.set_audio(path)
            self._update_status(self.project.info)
            self._schedule_preview()

    def clear_audio(self) -> None:
        self.project.set_audio(None)
        self._update_status(self.project.info)
        self._schedule_preview()

    def add_effect(self) -> None:
        name = self.effect_box.currentData()
        index = self.project.add_effect(name)
        self._refresh_steps(select=index)
        self._schedule_preview()

    def _move(self, delta: int) -> None:
        row = self.steps.currentRow()
        if row < 0:
            return
        new_row = self.project.move_step(row, delta)
        self._refresh_steps(select=new_row)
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
        stem = Path(self.project.input_path).stem
        suggested = str(Path(self.project.input_path).with_name(f"{stem}_vglitcher.mp4"))
        path, _ = QFileDialog.getSaveFileName(self, "Render video", suggested, "MP4 video (*.mp4)")
        if not path:
            return
        choice, ok = self._pick_scale()
        if not ok:
            return
        settings = RenderSettings(scale=choice)
        self._render = RenderThread(self.project, path, settings)
        self._render.progress.connect(self._on_render_progress)
        self._render.succeeded.connect(self._on_render_done)
        self._render.failed.connect(self._on_render_failed)
        self._render.finished.connect(self._on_render_finished)
        self.progress.setRange(0, 0)
        self.progress.setFormat("Rendering…")
        self.progress.show()
        self._update_enabled()
        self._render.start()

    def _pick_scale(self) -> tuple[float, bool]:
        from PySide6.QtWidgets import QInputDialog

        labels = [label for label, _ in SCALES]
        label, ok = QInputDialog.getItem(self, "Render quality", "Resolution:", labels, 1, False)
        scale = dict(SCALES)[label] if ok else 1.0
        return scale, ok

    def _on_render_progress(self, done: int, total: int) -> None:
        if total:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
            self.progress.setFormat(f"Rendering %p%  ({done}/{total})")
        else:
            self.progress.setRange(0, 0)

    def _on_render_done(self, message: str) -> None:
        self.statusBar().showMessage(f"Render complete: {message}")

    def _on_render_failed(self, message: str) -> None:
        QMessageBox.critical(self, "Render failed", message)

    def _on_render_finished(self) -> None:
        self._render = None
        self.progress.hide()
        self._update_enabled()

    # --- preview ---------------------------------------------------------

    def _schedule_preview(self) -> None:
        self._preview_timer.start()

    def _request_preview(self) -> None:
        if self.project.input_path is None or self._render is not None:
            return
        self.frame_label.setText(f"{self.frame_slider.value() + 1}/{self.project.frame_count}")
        self._preview_generation += 1
        generation = self._preview_generation
        steps, bindings = self.project.snapshot()
        task = PreviewTask(
            generation,
            lambda g: g == self._preview_generation,
            (self.project.input_path, self.project.info, steps, bindings,
             self.project.audio_track, self.frame_slider.value(), 640),
        )
        task.signals.done.connect(self._on_preview_done)
        task.signals.failed.connect(self._on_preview_failed)
        self._pool.start(task)

    def _on_preview_done(self, generation: int, frame) -> None:
        if generation == self._preview_generation:
            self.preview.set_frame(frame)

    def _on_preview_failed(self, generation: int, message: str) -> None:
        if generation == self._preview_generation:
            self.statusBar().showMessage(f"Preview error: {message}", 10000)

    def _update_status(self, info) -> None:
        if info is None:
            return
        audio = self.project.audio_path or ("video audio" if info.has_audio else "no audio")
        self.statusBar().showMessage(
            f"{Path(self.project.input_path).name}  ·  {info.width}x{info.height}  ·  "
            f"{info.fps:g} fps  ·  {self.project.frame_count} frames  ·  audio: {Path(audio).name if self.project.audio_path else audio}"
        )
        self._update_enabled()
