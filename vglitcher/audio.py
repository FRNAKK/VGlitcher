"""Audio analysis: turns a sound into per-frame control signals in [0, 1].

Every signal is one of ``FEATURES``:

- ``rms``   overall loudness
- ``sub``   20–150 Hz (kick, sub bass)
- ``low``   150–500 Hz (bass, low toms)
- ``mid``   500–2000 Hz (voices, snares, synths)
- ``high``  2–8 kHz (hats, sibilance, cymbals)
- ``onset`` spectral flux: positive jumps in the spectrum, i.e. attacks and hits

Offline analysis (an imported file) normalises each signal by its 98th percentile
over the whole track. The live analyser (``LiveAnalyzer``) cannot see the future,
so it normalises against a slowly decaying running peak instead. Both use the same
band layout and the same attack/release smoothing, so a binding behaves alike.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

FEATURES: tuple[str, ...] = ("rms", "sub", "low", "mid", "high", "onset")

# Band edges in Hz, inclusive lower / exclusive upper.
BANDS: dict[str, tuple[float, float]] = {
    "sub": (20.0, 150.0),
    "low": (150.0, 500.0),
    "mid": (500.0, 2000.0),
    "high": (2000.0, 8000.0),
}

DEFAULT_WINDOW = 2048
# Per-frame smoothing coefficients: how fast a signal rises to a new peak and how
# fast it falls back. Onsets are kept spiky on purpose; levels glide.
_LEVEL_SMOOTHING = (0.8, 0.3)
_ONSET_SMOOTHING = (1.0, 0.5)


@dataclass
class FeatureTrack:
    """Precomputed features, one value per video frame."""

    fps: float
    data: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(next(iter(self.data.values()))) if self.data else 0

    def at(self, frame: int) -> dict[str, float]:
        """Feature values for a frame index; out-of-range indices clamp to the ends."""
        n = len(self)
        if n == 0:
            return {name: 0.0 for name in FEATURES}
        i = min(max(int(frame), 0), n - 1)
        return {name: float(self.data[name][i]) for name in FEATURES}


def _hann(window: int) -> np.ndarray:
    return np.hanning(window).astype(np.float32)


def _magnitudes(windows: np.ndarray) -> np.ndarray:
    """Magnitude spectrum of each row, scaled so a full-scale sine reads about 1."""
    win = windows.shape[1]
    spec = np.fft.rfft(windows * _hann(win), axis=1)
    return (np.abs(spec) * (2.0 / win)).astype(np.float32)


def _band_masks(window: int, sample_rate: int) -> dict[str, np.ndarray]:
    freqs = np.fft.rfftfreq(window, d=1.0 / sample_rate)
    return {name: (freqs >= lo) & (freqs < hi) for name, (lo, hi) in BANDS.items()}


def _raw_features(windows: np.ndarray, sample_rate: int, prev_mags: np.ndarray | None) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Un-normalised features for a batch of windows; returns the last spectrum for chaining."""
    win = windows.shape[1]
    mags = _magnitudes(windows)
    out: dict[str, np.ndarray] = {"rms": np.sqrt(np.mean(windows.astype(np.float64) ** 2, axis=1)).astype(np.float32)}
    for name, mask in _band_masks(win, sample_rate).items():
        # Band power (root of summed squared magnitudes): a pure tone in a band reads
        # the same whatever the band's width, unlike a mean over bins.
        out[name] = np.sqrt(np.sum(mags[:, mask] ** 2, axis=1))
    before = np.vstack([prev_mags[None, :], mags[:-1]]) if prev_mags is not None else np.vstack([mags[:1], mags[:-1]])
    out["onset"] = np.maximum(mags - before, 0.0).sum(axis=1)
    return out, mags[-1]


# Below this level a signal counts as silence. Without a floor, normalising a
# quiet band against its own peak would turn leakage and noise into full-scale output.
NOISE_FLOOR = 0.02


def _normalise_by_percentile(x: np.ndarray) -> np.ndarray:
    peak = float(np.percentile(x, 98)) if x.size else 0.0
    return np.clip(x / max(peak, NOISE_FLOOR), 0.0, 1.0).astype(np.float32)


def _smooth(x: np.ndarray, attack: float, release: float) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float32)
    acc = 0.0
    for i, value in enumerate(x):
        coef = attack if value > acc else release
        acc += (float(value) - acc) * coef
        out[i] = acc
    return out


def _smoothing_for(name: str) -> tuple[float, float]:
    return _ONSET_SMOOTHING if name == "onset" else _LEVEL_SMOOTHING


def analyze_samples(
    samples: np.ndarray,
    sample_rate: int,
    fps: float,
    n_frames: int | None = None,
    *,
    window: int = DEFAULT_WINDOW,
    batch: int = 1024,
) -> FeatureTrack:
    """Compute one value per video frame from a mono float32 signal.

    Frame ``i`` looks at the ``window`` samples centred on ``i / fps`` seconds.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    duration = len(samples) / float(sample_rate)
    if n_frames is None:
        n_frames = int(np.ceil(duration * fps))
    if n_frames <= 0 or samples.size == 0:
        return FeatureTrack(fps=fps, data={name: np.zeros(max(n_frames, 0), np.float32) for name in FEATURES})

    half = window // 2
    padded = np.concatenate([np.zeros(half, np.float32), samples, np.zeros(window, np.float32)])
    centers = np.clip(np.round(np.arange(n_frames) / fps * sample_rate).astype(np.int64), 0, len(samples))

    raw: dict[str, list[np.ndarray]] = {name: [] for name in FEATURES}
    prev: np.ndarray | None = None
    for start in range(0, n_frames, batch):
        idx = centers[start:start + batch]
        windows = padded[idx[:, None] + np.arange(window)[None, :]]
        part, prev = _raw_features(windows, sample_rate, prev)
        for name in FEATURES:
            raw[name].append(part[name])

    data: dict[str, np.ndarray] = {}
    for name in FEATURES:
        normalised = _normalise_by_percentile(np.concatenate(raw[name]))
        attack, release = _smoothing_for(name)
        data[name] = _smooth(normalised, attack, release)
    return FeatureTrack(fps=fps, data=data)


class LiveAnalyzer:
    """Streaming version of :func:`analyze_samples` for an audio input device.

    ``feed`` accepts audio chunks as they arrive (any thread). ``snapshot`` returns
    the current feature values and is meant to be called at the UI or render rate.
    """

    def __init__(self, sample_rate: int, window: int = DEFAULT_WINDOW, peak_decay: float = 0.995) -> None:
        self.sample_rate = sample_rate
        self.window = window
        self._peak_decay = peak_decay
        self._buffer = np.zeros(window, dtype=np.float32)
        self._prev_mags: np.ndarray | None = None
        self._peaks = {name: NOISE_FLOOR for name in FEATURES}
        self._smoothed = {name: 0.0 for name in FEATURES}
        self._lock = threading.Lock()

    def feed(self, chunk: np.ndarray) -> None:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return
        with self._lock:
            if chunk.size >= self.window:
                self._buffer = chunk[-self.window:].copy()
            else:
                self._buffer = np.concatenate([self._buffer[chunk.size:], chunk])

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            windows = self._buffer[None, :].copy()
            raw, self._prev_mags = _raw_features(windows, self.sample_rate, self._prev_mags)
            result: dict[str, float] = {}
            for name in FEATURES:
                value = float(raw[name][0])
                self._peaks[name] = max(value, self._peaks[name] * self._peak_decay, NOISE_FLOOR)
                target = min(value / self._peaks[name], 1.0)
                attack, release = _smoothing_for(name)
                current = self._smoothed[name]
                current += (target - current) * (attack if target > current else release)
                self._smoothed[name] = current
                result[name] = current
            return result
