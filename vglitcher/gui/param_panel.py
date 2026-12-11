"""Parameter editor for the selected effect: value widgets plus an audio binding per numeric parameter."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QLabel, QSpinBox, QWidget,
)

from vglitcher.audio import FEATURES
from vglitcher.base import BoolParam, EnumParam, FloatParam, IntParam
from vglitcher.project import Project

NO_SOURCE = "none"


class ParamPanel(QWidget):
    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._project: Project | None = None
        self._index: int | None = None
        self._grid = QGridLayout(self)
        self._grid.setColumnStretch(1, 1)
        self._grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._loading = False

    def clear(self, message: str = "Select an effect to edit its parameters.") -> None:
        self._index = None
        while self._grid.count():
            item = self._grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        label = QLabel(message)
        label.setWordWrap(True)
        label.setProperty("class", "muted")
        self._grid.addWidget(label, 0, 0, 1, 3)

    def show_step(self, project: Project, index: int) -> None:
        self.clear("")
        self._project = project
        self._index = index
        step = project.steps[index]
        self._loading = True
        try:
            self._grid.itemAtPosition(0, 0).widget().setText(step.effect.description)
            self._grid.itemAtPosition(0, 0).widget().setProperty("class", "muted")
            for row, param in enumerate(step.effect.params, start=1):
                name = QLabel(param.label)
                name.setToolTip(param.help)
                self._grid.addWidget(name, row, 0)
                self._grid.addWidget(self._value_widget(param, step.values[param.name]), row, 1)
                if isinstance(param, (IntParam, FloatParam)):
                    self._grid.addWidget(self._audio_widgets(param.name), row, 2)
        finally:
            self._loading = False

    # --- widgets ---------------------------------------------------------

    def _value_widget(self, param, value):
        if isinstance(param, BoolParam):
            box = QCheckBox()
            box.setChecked(bool(value))
            box.toggled.connect(lambda v, n=param.name: self._set(n, v))
            return box
        if isinstance(param, EnumParam):
            combo = QComboBox()
            combo.addItems(list(param.options))
            combo.setCurrentText(str(value))
            combo.currentTextChanged.connect(lambda v, n=param.name: self._set(n, v))
            return combo
        if isinstance(param, IntParam):
            spin = QSpinBox()
            spin.setRange(param.min, param.max)
            spin.setSingleStep(param.step)
            spin.setValue(int(value))
            spin.setToolTip(param.help)
            spin.valueChanged.connect(lambda v, n=param.name: self._set(n, v))
            return spin
        spin = QDoubleSpinBox()
        spin.setRange(param.min, param.max)
        spin.setDecimals(3)
        spin.setSingleStep(param.step)
        spin.setValue(float(value))
        spin.setToolTip(param.help)
        spin.valueChanged.connect(lambda v, n=param.name: self._set(n, v))
        return spin

    def _audio_widgets(self, name: str) -> QWidget:
        holder = QWidget()
        row = QGridLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        source = QComboBox()
        source.addItem("No audio", NO_SOURCE)
        for feature in FEATURES:
            source.addItem(f"Audio: {feature}", feature)
        amount = QDoubleSpinBox()
        amount.setRange(-1.0, 1.0)
        amount.setSingleStep(0.05)
        amount.setDecimals(2)
        amount.setToolTip("How far the sound moves the value: positive up with the sound, negative down.")
        binding = self._project.binding_for(self._index, name)
        if binding is None:
            amount.setValue(1.0)
        else:
            source.setCurrentIndex(source.findData(binding.source))
            amount.setValue(binding.amount)
        amount.setEnabled(binding is not None)
        source.currentIndexChanged.connect(lambda _i, n=name, s=source, a=amount: self._set_binding(n, s, a))
        amount.valueChanged.connect(lambda _v, n=name, s=source, a=amount: self._set_binding(n, s, a))
        row.addWidget(source, 0, 0)
        row.addWidget(amount, 0, 1)
        return holder

    # --- writes into the project ----------------------------------------

    def _set(self, name: str, value) -> None:
        if self._loading or self._project is None:
            return
        self._project.set_value(self._index, name, value)
        self.changed.emit()

    def _set_binding(self, name: str, source_box: QComboBox, amount_box: QDoubleSpinBox) -> None:
        if self._loading or self._project is None:
            return
        source = source_box.currentData()
        amount_box.setEnabled(source != NO_SOURCE)
        self._project.set_binding(
            self._index, name, None if source == NO_SOURCE else source, amount_box.value()
        )
        self.changed.emit()
