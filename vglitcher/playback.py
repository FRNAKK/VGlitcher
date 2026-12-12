"""Playback clock for the preview.

The playhead tells the preview which frame to show and which audio features apply.
When the audio can be played through an output device, the playhead follows the
audio samples actually sent to the device, so picture and sound stay in step.
Without an output device (or without audio), it follows the wall clock instead.
"""

from __future__ import annotations

import threading
import time

import numpy as np


class Playhead:
    def __init__(self, samples: np.ndarray | None, sample_rate: int, duration: float) -> None:
        self._samples = None if samples is None or len(samples) == 0 else np.asarray(samples, np.float32)
        self._sample_rate = sample_rate
        self._duration = float(duration)
        self._lock = threading.Lock()
        self._cursor = 0  # samples sent to the output (audio clock)
        self._base = 0.0  # position in seconds when playing stopped or was last moved
        self._started: float | None = None  # wall clock time when playing started
        self._playing = False
        self._stream = None
        self._use_audio = self._samples is not None

    @property
    def playing(self) -> bool:
        return self._playing

    @property
    def uses_audio_clock(self) -> bool:
        return self._use_audio

    def position(self) -> float:
        with self._lock:
            return self._position_locked()

    def _position_locked(self) -> float:
        if self._use_audio:
            return self._cursor / float(self._sample_rate)
        if self._playing and self._started is not None:
            return self._base + (time.monotonic() - self._started)
        return self._base

    def ended(self) -> bool:
        return self._duration > 0 and self.position() >= self._duration

    def play(self) -> None:
        with self._lock:
            if self._playing:
                return
            self._playing = True
            if not self._use_audio:
                self._started = time.monotonic()
        if self._use_audio and self._stream is None:
            self._open_stream()

    def pause(self) -> None:
        with self._lock:
            if not self._playing:
                return
            self._base = self._position_locked()
            self._playing = False
            self._started = None

    def seek(self, seconds: float) -> None:
        seconds = min(max(float(seconds), 0.0), self._duration or 0.0)
        with self._lock:
            self._base = seconds
            self._cursor = int(seconds * self._sample_rate)
            if self._playing and not self._use_audio:
                self._started = time.monotonic()

    def close(self) -> None:
        self.pause()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _open_stream(self) -> None:
        try:
            import sounddevice as sd

            def callback(outdata, frames, time_info, status) -> None:  # audio thread
                with self._lock:
                    if not self._playing or self._samples is None:
                        outdata[:] = 0
                        return
                    start = self._cursor
                    chunk = self._samples[start:start + frames]
                    outdata[: len(chunk), 0] = chunk
                    outdata[len(chunk):] = 0
                    self._cursor = start + len(chunk)

            self._stream = sd.OutputStream(
                samplerate=self._sample_rate, channels=1, dtype="float32",
                blocksize=1024, callback=callback,
            )
            self._stream.start()
        except Exception:
            # No output device: keep the same position and follow the wall clock from here.
            with self._lock:
                self._use_audio = False
                self._base = self._cursor / float(self._sample_rate)
                self._started = time.monotonic()
            self._stream = None
