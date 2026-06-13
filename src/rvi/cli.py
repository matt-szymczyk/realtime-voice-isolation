from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Sequence

from rvi.audio import RealTimePipeline, format_stats, parse_latency
from rvi.backends import BackendConfig, available_backend_names, create_backend
from rvi.devices import (
    check_audio_settings,
    default_devices,
    devices_as_json,
    format_device_table,
    list_audio_devices,
    resolve_input_device,
    resolve_output_device,
)
from rvi.profile import load_voice_profile, record_enrollment, save_voice_profile


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"rvi: error: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rvi", description="Realtime Voice Isolation prototype")
    parser.add_argument("--version", action="store_true", help="show package version and exit")
    subparsers = parser.add_subparsers(dest="command")

    list_devices = subparsers.add_parser("list-devices", help="list available audio devices")
    list_devices.add_argument("--json", action="store_true", help="print devices as JSON")
    list_devices.set_defaults(func=cmd_list_devices)

    backends = subparsers.add_parser("backends", help="list available processing backends")
    backends.set_defaults(func=cmd_backends)

    check_settings = subparsers.add_parser(
        "check-settings",
        help="validate selected audio settings without opening a live stream",
    )
    add_device_settings_args(check_settings)
    check_settings.set_defaults(func=cmd_check_settings)

    enroll = subparsers.add_parser("enroll", help="record a local voice enrollment profile")
    enroll.add_argument("--duration", type=float, default=20.0, help="recording duration in seconds")
    enroll.add_argument("--output", required=True, help="profile path to write, for example profile.rvi")
    enroll.add_argument("--input", dest="input_device", help="input device index or name substring")
    enroll.add_argument("--samplerate", type=int, default=44_100, help="sample rate")
    enroll.add_argument("--channels", type=int, default=1, help="input channels")
    enroll.add_argument("--blocksize", type=int, default=480, help="audio block size in frames")
    enroll.set_defaults(func=cmd_enroll)

    run = subparsers.add_parser("run", help="run real-time microphone processing")
    run.add_argument("--input", dest="input_device", help="input device index or name substring")
    run.add_argument("--output", dest="output_device", help="output device index or name substring")
    run.add_argument("--profile", help="profile path created by `rvi enroll`")
    run.add_argument("--backend", default="passthrough", help="backend name")
    run.add_argument("--samplerate", type=int, default=44_100, help="sample rate")
    run.add_argument("--blocksize", type=int, default=480, help="audio block size in frames")
    run.add_argument("--input-channels", type=int, default=1, help="number of input channels")
    run.add_argument("--output-channels", type=int, default=2, help="number of output channels")
    run.add_argument("--latency", default="low", help="PortAudio latency: low, high, or seconds")
    run.add_argument("--queue-ms", type=float, default=250.0, help="internal queue size in milliseconds")
    run.add_argument("--report-interval", type=float, default=1.0, help="stats print interval in seconds")
    run.add_argument("--duration", type=float, help="optional run duration in seconds")
    run.add_argument("--gain-db", type=float, default=0.0, help="gain-gate gain in dB")
    run.add_argument("--gate-threshold-db", type=float, default=-50.0, help="gain-gate threshold in dBFS")
    run.add_argument("--gate-floor-db", type=float, default=-80.0, help="gain-gate closed level in dB")
    run.set_defaults(func=cmd_run)

    parser.set_defaults(func=cmd_root)
    return parser


def add_device_settings_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", dest="input_device", help="input device index or name substring")
    parser.add_argument("--output", dest="output_device", help="output device index or name substring")
    parser.add_argument("--samplerate", type=int, default=44_100, help="sample rate")
    parser.add_argument("--input-channels", type=int, default=1, help="number of input channels")
    parser.add_argument("--output-channels", type=int, default=2, help="number of output channels")


def cmd_root(args: argparse.Namespace) -> int:
    if args.version:
        from rvi import __version__

        print(__version__)
        return 0
    build_parser().print_help()
    return 0


def cmd_list_devices(args: argparse.Namespace) -> int:
    devices = list_audio_devices()
    if args.json:
        print(devices_as_json(devices))
        return 0

    default_input, default_output = default_devices()
    print(format_device_table(devices))
    print()
    print(f"default input:  {default_input if default_input is not None else 'none'}")
    print(f"default output: {default_output if default_output is not None else 'none'}")
    return 0


def cmd_backends(_args: argparse.Namespace) -> int:
    for backend in available_backend_names():
        print(backend)
    return 0


def cmd_check_settings(args: argparse.Namespace) -> int:
    input_device = resolve_input_device(args.input_device)
    output_device = resolve_output_device(args.output_device)
    result = check_audio_settings(
        input_device=input_device,
        output_device=output_device,
        samplerate=args.samplerate,
        input_channels=args.input_channels,
        output_channels=args.output_channels,
    )
    print(
        "Settings OK: "
        f"input={result.input_device if result.input_device is not None else 'default'} "
        f"output={result.output_device if result.output_device is not None else 'default'} "
        f"samplerate={result.samplerate} "
        f"input_channels={result.input_channels} "
        f"output_channels={result.output_channels}"
    )
    return 0


def cmd_enroll(args: argparse.Namespace) -> int:
    input_device = resolve_input_device(args.input_device)
    print(
        f"Recording {args.duration:.1f}s enrollment at {args.samplerate} Hz "
        f"({args.channels} channel(s))."
    )
    result = record_enrollment(
        duration_seconds=args.duration,
        samplerate=args.samplerate,
        channels=args.channels,
        blocksize=args.blocksize,
        input_device=input_device,
    )
    output = Path(args.output)
    save_voice_profile(result.profile, output)
    print(f"Saved profile: {output}")
    print(
        f"frames={result.frames_recorded} "
        f"rms={result.profile.features.rms:.5f} "
        f"peak={result.profile.features.peak:.5f} "
        f"dropped_blocks={result.dropped_blocks} "
        f"input_overflows={result.input_overflows}"
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if args.duration is not None and args.duration <= 0:
        raise ValueError("duration must be greater than zero.")

    input_device = resolve_input_device(args.input_device)
    output_device = resolve_output_device(args.output_device)
    backend_name = args.backend.strip().lower()
    profile = None
    if args.profile:
        profile = load_voice_profile(args.profile)
    if backend_name in {"target-speaker", "target-speaker-experimental"} and profile is None:
        raise ValueError("The target-speaker backend requires --profile.")

    config = BackendConfig(
        gain_db=args.gain_db,
        gate_threshold_db=args.gate_threshold_db,
        gate_floor_db=args.gate_floor_db,
        samplerate=args.samplerate,
        blocksize=args.blocksize,
    )
    backend = create_backend(backend_name, config=config, profile=profile)
    pipeline = RealTimePipeline(
        backend=backend,
        input_device=input_device,
        output_device=output_device,
        samplerate=args.samplerate,
        blocksize=args.blocksize,
        input_channels=args.input_channels,
        output_channels=args.output_channels,
        latency=parse_latency(args.latency),
        queue_ms=args.queue_ms,
    )

    print(
        f"Starting backend={backend_name} samplerate={args.samplerate} "
        f"blocksize={args.blocksize} input={input_device if input_device is not None else 'default'} "
        f"output={output_device if output_device is not None else 'default'}"
    )
    if args.duration is None:
        print("Press Ctrl+C to stop.")
    else:
        print(f"Running for {args.duration:.1f}s.")
    pipeline.start()
    try:
        deadline = None if args.duration is None else time.monotonic() + args.duration
        while deadline is None or time.monotonic() < deadline:
            sleep_for = max(args.report_interval, 0.1)
            if deadline is not None:
                sleep_for = min(sleep_for, max(deadline - time.monotonic(), 0.0))
            if sleep_for > 0:
                time.sleep(sleep_for)
            print(format_stats(pipeline.stats.snapshot()), flush=True)
    finally:
        pipeline.stop()
        print(format_stats(pipeline.stats.snapshot()))
        print("Stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
