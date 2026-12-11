"""Command line interface: ``vglitcher <command> ...``."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from vglitcher import __version__
from vglitcher.audio import FEATURES, LiveAnalyzer
from vglitcher.chain import build_step, parse_binding, parse_effect_spec, validate_bindings
from vglitcher.live import LiveUnavailable
from vglitcher.registry import all_effects
from vglitcher.render import RenderSettings, audio_features_for, render
from vglitcher.video import FFmpegError, probe


def _cmd_effects(args: argparse.Namespace) -> int:
    by_category: dict[str, list] = {}
    for effect in all_effects():
        by_category.setdefault(effect.category, []).append(effect)
    for category in sorted(by_category):
        print(f"\n{category}")
        for effect in sorted(by_category[category], key=lambda e: e.name):
            print(f"  {effect.name:<20} {effect.label}")
            if args.verbose:
                for param in effect.params:
                    print(f"      {param.name:<18} {type(param).__name__:<10} default={param.default!r}")
    print()
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    info = probe(args.file)
    print(f"size      {info.width}x{info.height}")
    print(f"fps       {info.fps:.3f}")
    print(f"duration  {info.duration if info.duration is not None else 'unknown'} s")
    print(f"frames    {info.frame_count if info.frame_count is not None else 'unknown'}")
    print(f"audio     {'yes' if info.has_audio else 'no'}")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    source = args.audio or args.file
    if args.fps is None:
        # Audio-only files have no video stream; fall back to 30 fps for them.
        try:
            args.fps = probe(args.file).fps
        except FFmpegError:
            args.fps = 30.0
    track = audio_features_for(source, args.fps, None)
    print(f"{len(track)} frames at {args.fps:g} fps from {source}")
    for name in FEATURES:
        values = track.data[name]
        print(f"  {name:<6} mean {values.mean():.3f}   peak {values.max():.3f}")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["frame", *FEATURES])
            for i in range(len(track)):
                writer.writerow([i, *(f"{track.data[name][i]:.4f}" for name in FEATURES)])
        print(f"wrote {args.csv}")
    return 0


def _build_chain(args: argparse.Namespace):
    from vglitcher import preset as preset_io

    steps, bindings = [], []
    if args.preset:
        steps, bindings = preset_io.load(args.preset)
    for spec in args.effect or []:
        name, overrides = parse_effect_spec(spec)
        steps.append(build_step(name, overrides))
    for spec in args.bind or []:
        bindings.append(parse_binding(spec))
    validate_bindings(steps, bindings)
    return steps, bindings


def _cmd_render(args: argparse.Namespace) -> int:
    from vglitcher import preset as preset_io

    steps, bindings = _build_chain(args)
    if not steps:
        print("error: give --preset or at least one --effect", file=sys.stderr)
        return 2
    if args.save_preset:
        preset_io.save(args.save_preset, steps, bindings)
        print(f"saved preset {args.save_preset}")

    settings = RenderSettings(
        scale=args.scale,
        fps=args.fps,
        max_frames=args.max_frames,
        crf=args.crf,
        encoder_preset=args.speed,
        audio=args.audio,
        keep_audio=not args.no_audio,
    )

    def progress(done: int, total: int | None) -> None:
        if total:
            print(f"\r  frame {done}/{total} ({100 * done / total:5.1f}%)", end="", flush=True)
        else:
            print(f"\r  frame {done}", end="", flush=True)

    report = render(args.input, args.output, steps, bindings, settings, progress=progress)
    print()
    print(
        f"done: {report.frames} frames at {report.width}x{report.height}, "
        f"{report.fps:g} fps, {report.seconds:.1f} s -> {args.output}"
    )
    return 0


def _cmd_devices(args: argparse.Namespace) -> int:
    from vglitcher.live import list_input_devices

    devices = list_input_devices()
    if not devices:
        print("no audio input devices found")
        return 1
    for device in devices:
        print(f"[{device['index']:>3}] {device['name']}  ({device['channels']} ch, {device['sample_rate']:.0f} Hz)")
    return 0


def _cmd_listen(args: argparse.Namespace) -> int:
    from vglitcher.live import LiveInput

    analyzer = LiveAnalyzer(sample_rate=args.rate)
    print("listening, Ctrl+C to stop")
    with LiveInput(analyzer, device=args.device):
        end = time.monotonic() + args.seconds if args.seconds else float("inf")
        try:
            while time.monotonic() < end:
                values = analyzer.snapshot()
                bars = "  ".join(f"{name} {'#' * int(values[name] * 20):<20}" for name in FEATURES)
                print(f"\r{bars}", end="", flush=True)
                time.sleep(1 / 20)
        except KeyboardInterrupt:
            pass
    print()
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    from vglitcher.gui.app import run

    return run([sys.argv[0]])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vglitcher", description="Audio-reactive video glitcher.")
    parser.add_argument("--version", action="version", version=f"vglitcher {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("effects", help="list the available effects")
    p.add_argument("-v", "--verbose", action="store_true", help="also list parameters")
    p.set_defaults(func=_cmd_effects)

    p = sub.add_parser("probe", help="show video stream information")
    p.add_argument("file")
    p.set_defaults(func=_cmd_probe)

    p = sub.add_parser("analyze", help="print audio features for a video or audio file")
    p.add_argument("file", help="video or audio file")
    p.add_argument("--audio", help="analyse this audio file instead")
    p.add_argument("--fps", type=float, help="frame rate to analyse at (default: the video's)")
    p.add_argument("--csv", help="also write the per-frame values to a CSV file")
    p.set_defaults(func=_cmd_analyze)

    p = sub.add_parser("render", help="render a video through an effect chain")
    p.add_argument("input", help="input video")
    p.add_argument("-o", "--output", required=True, help="output .mp4")
    p.add_argument("--preset", help="JSON preset with steps and bindings")
    p.add_argument(
        "-e", "--effect", action="append",
        help="append an effect, optionally with values: 'rgb_shift:r_dx=20,b_dx=-20' (repeatable)",
    )
    p.add_argument(
        "-b", "--bind", action="append",
        help="audio binding STEP:PARAM:SOURCE:AMOUNT, e.g. '0:r_dx:low:0.8' (repeatable)",
    )
    p.add_argument("--audio", help="external audio file that drives the bindings and is muxed in")
    p.add_argument("--no-audio", action="store_true", help="leave the audio track out of the output")
    p.add_argument("--save-preset", help="write the final chain and bindings to this JSON file")
    p.add_argument("--scale", type=float, default=1.0, help="resize factor, e.g. 0.5 for quick previews")
    p.add_argument("--fps", type=float, help="output frame rate (default: the input's)")
    p.add_argument("--max-frames", type=int, help="stop after this many frames")
    p.add_argument("--crf", type=int, default=18, help="x264 quality, lower is better (default 18)")
    p.add_argument("--speed", default="medium", help="x264 preset: ultrafast ... veryslow (default medium)")
    p.set_defaults(func=_cmd_render)

    p = sub.add_parser("gui", help="open the desktop interface")
    p.set_defaults(func=_cmd_gui)

    p = sub.add_parser("devices", help="list audio input devices for live mode")
    p.set_defaults(func=_cmd_devices)

    p = sub.add_parser("listen", help="show live audio levels from an input device")
    p.add_argument("--device", type=int, help="device index from 'vglitcher devices'")
    p.add_argument("--seconds", type=float, default=0, help="stop after N seconds (default: run until Ctrl+C)")
    p.add_argument("--rate", type=int, default=44100, help="sample rate (default 44100)")
    p.set_defaults(func=_cmd_listen)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except LiveUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except (FileNotFoundError, FFmpegError, ValueError, KeyError) as exc:
        print(f"error: {exc.args[0] if isinstance(exc, KeyError) and exc.args else exc}", file=sys.stderr)
        return 2
