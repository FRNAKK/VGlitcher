"""Live audio input (microphone, line-in, audio interface) feeding a LiveAnalyzer.

``sounddevice`` is imported lazily, so the rest of the package works without it.
Install it with ``pip install vglitcher[live]``.
"""

from __future__ import annotations

from typing import Any

from vglitcher.audio import LiveAnalyzer


class LiveUnavailable(RuntimeError):
    """sounddevice or PortAudio is missing, or no input device is available."""


def _sounddevice():
    try:
        import sounddevice
    except (ImportError, OSError) as exc:
        raise LiveUnavailable(
            "live audio needs the 'sounddevice' package (pip install vglitcher[live])"
        ) from exc
    return sounddevice


def list_input_devices() -> list[dict[str, Any]]:
    """Input-capable devices as dicts with index, name, channels and default sample rate."""
    sd = _sounddevice()
    devices = []
    for index, info in enumerate(sd.query_devices()):
        if info["max_input_channels"] > 0:
            devices.append(
                {
                    "index": index,
                    "name": info["name"],
                    "channels": int(info["max_input_channels"]),
                    "sample_rate": float(info["default_samplerate"]),
                }
            )
    return devices


class LiveInput:
    """Context manager: streams mono audio from a device into a LiveAnalyzer."""

    def __init__(
        self,
        analyzer: LiveAnalyzer,
        device: int | str | None = None,
        block_size: int = 512,
    ) -> None:
        self.analyzer = analyzer
        self.device = device
        self.block_size = block_size
        self._stream = None

    def start(self) -> None:
        sd = _sounddevice()

        def callback(indata, frames, time_info, status) -> None:  # runs on the audio thread
            self.analyzer.feed(indata[:, 0])

        try:
            self._stream = sd.InputStream(
                samplerate=self.analyzer.sample_rate,
                channels=1,
                dtype="float32",
                device=self.device,
                blocksize=self.block_size,
                callback=callback,
            )
            self._stream.start()
        except Exception as exc:  # PortAudio raises several exception types
            raise LiveUnavailable(f"cannot open audio input {self.device!r}: {exc}") from exc

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def __enter__(self) -> "LiveInput":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()
