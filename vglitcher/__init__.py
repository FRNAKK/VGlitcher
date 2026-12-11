"""VGlitcher: audio-reactive glitch effects for video.

The effect library is the one from Glitcher (per-frame numpy effects). Frames come from
and go to ffmpeg, and audio drives effect parameters from an imported file or a live input.
"""

from vglitcher import effects as _effects  # noqa: F401  (importing registers every effect)

__version__ = "0.1.0"
