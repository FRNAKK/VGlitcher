"""Starts the desktop interface."""

from __future__ import annotations

import sys


def run(argv: list[str] | None = None) -> int:
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        raise SystemExit("the interface needs PySide6: pip install vglitcher[gui]") from exc
    from vglitcher.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv if argv is None else argv)
    window = MainWindow()
    window.show()
    return app.exec()
