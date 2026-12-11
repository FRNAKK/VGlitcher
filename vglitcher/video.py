"""Video I/O through ffmpeg pipes.

Frames are decoded as raw RGB24 from one ffmpeg process and encoded as raw RGB24
into another. No OpenCV / PyAV: the only binary needed is ffmpeg, which
``imageio-ffmpeg`` ships for Windows, macOS and Linux. Set ``VGLITCHER_FFMPEG``
to use a different binary.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


class FFmpegError(RuntimeError):
    """ffmpeg is missing or exited with an error."""


def ffmpeg_path() -> str:
    override = os.environ.get("VGLITCHER_FFMPEG")
    if override:
        return override
    try:
        import imageio_ffmpeg
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise FFmpegError("imageio-ffmpeg is not installed and VGLITCHER_FFMPEG is not set") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float | None
    has_audio: bool
    has_video: bool

    @property
    def frame_count(self) -> int | None:
        if self.duration is None:
            return None
        return int(round(self.duration * self.fps))


_VIDEO_RE = re.compile(r"Stream #\d+:\d+.*?Video:.*?,\s*(\d{2,5})x(\d{2,5})")
_FPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:fps|tbr)")
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


def parse_probe_output(text: str) -> VideoInfo:
    """Extract stream info from the banner ``ffmpeg -i`` prints on stderr."""
    has_audio = re.search(r"Stream #\d+:\d+.*?Audio:", text) is not None
    video_line = next((line for line in text.splitlines() if " Video: " in line), None)
    if video_line is None:
        raise FFmpegError("no video stream found")
    size = _VIDEO_RE.search(video_line)
    if size is None:
        raise FFmpegError(f"cannot read frame size from: {video_line.strip()}")
    fps_match = _FPS_RE.search(video_line)
    fps = float(fps_match.group(1)) if fps_match else 25.0
    duration = None
    dur = _DURATION_RE.search(text)
    if dur:
        h, m, s = dur.groups()
        duration = int(h) * 3600 + int(m) * 60 + float(s)
    return VideoInfo(
        width=int(size.group(1)),
        height=int(size.group(2)),
        fps=fps,
        duration=duration,
        has_audio=has_audio,
        has_video=True,
    )


def probe(path: str | Path) -> VideoInfo:
    """Read width, height, fps, duration and audio presence of a media file."""
    path = str(path)
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    proc = subprocess.run(
        [ffmpeg_path(), "-hide_banner", "-i", path],
        capture_output=True,
        text=True,
        creationflags=_NO_WINDOW,
    )
    # `ffmpeg -i file` without an output always exits non-zero; the banner is on stderr.
    return parse_probe_output(proc.stderr)


def read_frames(
    path: str | Path,
    width: int,
    height: int,
    *,
    max_frames: int | None = None,
    fps: float | None = None,
) -> Iterator[np.ndarray]:
    """Yield frames as (H, W, 3) uint8 RGB arrays, scaled to width x height."""
    cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path), "-an"]
    filters = [f"scale={width}:{height}:flags=lanczos"]
    if fps is not None:
        filters.append(f"fps={fps}")
    cmd += ["-vf", ",".join(filters), "-f", "rawvideo", "-pix_fmt", "rgb24"]
    if max_frames is not None:
        cmd += ["-frames:v", str(int(max_frames))]
    cmd += ["-"]
    frame_bytes = width * height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
    assert proc.stdout is not None and proc.stderr is not None
    reached_end = False
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                reached_end = True
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
    finally:
        # Closing stdout early makes ffmpeg exit on SIGPIPE, which is expected
        # when the caller stops iterating, so errors are only reported at EOF.
        proc.stdout.close()
        stderr = proc.stderr.read().decode("utf-8", "replace")
        proc.stderr.close()
        code = proc.wait()
        if reached_end and code != 0:
            raise FFmpegError(f"ffmpeg failed reading {path}: {stderr.strip()}")


def decode_audio(path: str | Path, sample_rate: int = 22050) -> np.ndarray:
    """Return the first audio stream of a file as mono float32 in [-1, 1]."""
    cmd = [
        ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(path), "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, creationflags=_NO_WINDOW)
    if proc.returncode != 0:
        raise FFmpegError(f"ffmpeg could not decode audio from {path}: {proc.stderr.decode('utf-8', 'replace').strip()}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


class VideoWriter:
    """Encode RGB frames to an H.264 MP4, optionally muxing audio from another file."""

    def __init__(
        self,
        output: str | Path,
        width: int,
        height: int,
        fps: float,
        *,
        audio_source: str | Path | None = None,
        crf: int = 18,
        preset: str = "medium",
    ) -> None:
        if width % 2 or height % 2:
            raise ValueError("width and height must be even for yuv420p output")
        self.width = width
        self.height = height
        self.frames_written = 0
        cmd = [
            ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps}",
            "-i", "-",
        ]
        if audio_source is not None:
            cmd += ["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-shortest"]
        cmd += [
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output),
        ]
        self._cmd = cmd
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW
        )

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError(f"expected uint8 frame {(self.height, self.width, 3)}, got {frame.shape} {frame.dtype}")
        assert self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.frames_written += 1

    def close(self) -> None:
        if self._proc.stdin:
            self._proc.stdin.close()
        stderr = self._proc.stderr.read().decode("utf-8", "replace") if self._proc.stderr else ""
        code = self._proc.wait()
        if code != 0:
            raise FFmpegError(f"ffmpeg encoding failed (exit {code}): {stderr.strip()}")

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            # Do not mask the original error with an encoder error.
            try:
                self.close()
            except FFmpegError:
                pass


def read_frame_at(path: str | Path, index: int, fps: float, width: int, height: int) -> np.ndarray:
    """One frame (H, W, 3) uint8 RGB at a frame index, scaled to width x height."""
    seconds = max(index, 0) / float(fps)
    cmd = [
        ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-ss", f"{seconds:.6f}", "-i", str(path), "-an",
        "-vf", f"scale={width}:{height}:flags=lanczos",
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, creationflags=_NO_WINDOW)
    expected = width * height * 3
    if proc.returncode != 0 or len(proc.stdout) != expected:
        raise FFmpegError(f"cannot read frame {index} of {path}: {proc.stderr.decode('utf-8', 'replace').strip()}")
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape(height, width, 3).copy()
