from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from typing import Sequence

import numpy as np

from rvi.activity import (
    EcapaTargetActivityScorer,
    activity_frames_as_dicts,
    frames_with_threshold,
    label_summary,
    save_target_gate_config,
    score_target_activity,
    suggest_threshold,
    write_activity_csv,
)
from rvi.audio import RealTimePipeline, format_stats, parse_latency
from rvi.backends import BackendConfig, available_backend_names, create_backend, target_gate_config_from_backend_config
from rvi.benchmark import compute_benchmark_metrics, metrics_as_dict, process_audio_offline, write_report
from rvi.devices import (
    check_audio_settings,
    default_devices,
    devices_as_json,
    format_device_table,
    list_audio_devices,
    resolve_input_device,
    resolve_output_device,
)
from rvi.embedding import compute_ecapa_embedding, gpu_diagnostics
from rvi.profile import create_voice_profile, decode_enrollment_audio, load_voice_profile, record_enrollment, save_voice_profile
from rvi.recording import record_audio
from rvi.segments import (
    TARGET_SILENT,
    TARGET_SPEECH,
    build_target_gate_script,
    default_segments_path,
    load_segments,
    segment_at,
    segment_label_at,
    script_duration_seconds,
    write_segments,
)
from rvi.wav import read_wav, write_wav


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

    doctor_gpu = subparsers.add_parser("doctor-gpu", help="report optional GPU backend setup")
    doctor_gpu.add_argument("--json", action="store_true", help="print diagnostics as JSON")
    doctor_gpu.set_defaults(func=cmd_doctor_gpu)

    doctor_stream = subparsers.add_parser("doctor-stream", help="validate Stream-TSE runtime and model package")
    doctor_stream.add_argument("--model", required=True, help="Stream-TSE model package directory")
    doctor_stream.add_argument("--json", action="store_true", help="print diagnostics as JSON")
    doctor_stream.set_defaults(func=cmd_doctor_stream)

    latency_probe = subparsers.add_parser("latency-probe", help="report model delay and optional device loopback")
    latency_probe.add_argument("--model", required=True, help="Stream-TSE model package directory")
    latency_probe.add_argument("--input", dest="input_device", help="loopback input device index or name")
    latency_probe.add_argument("--output", dest="output_device", help="probe output device index or name")
    latency_probe.add_argument("--device-roundtrip", action="store_true", help="emit and record a chirp")
    latency_probe.add_argument("--samplerate", type=int, default=48_000)
    latency_probe.add_argument("--blocksize", type=int, default=480)
    latency_probe.set_defaults(func=cmd_latency_probe)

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
    enroll.add_argument("--embedder", choices=("none", "ecapa"), default="none", help="optional speaker embedder")
    enroll.add_argument("--device", default="cuda:0", help="model device for optional embedding")
    enroll.set_defaults(func=cmd_enroll)

    profile_from_wav = subparsers.add_parser(
        "profile-from-wav",
        help="create a voice profile from a WAV segment",
    )
    profile_from_wav.add_argument("--input", required=True, help="input WAV path")
    profile_from_wav.add_argument("--output", required=True, help="profile path to write")
    profile_from_wav.add_argument("--start", type=float, default=0.0, help="segment start in seconds")
    profile_from_wav.add_argument("--duration", type=float, help="segment duration in seconds")
    profile_from_wav.add_argument("--embedder", choices=("none", "ecapa"), default="ecapa", help="optional speaker embedder")
    profile_from_wav.add_argument("--device", default="cuda:0", help="model device for optional embedding")
    profile_from_wav.set_defaults(func=cmd_profile_from_wav)

    capture = subparsers.add_parser("capture", help="record a benchmark room capture to WAV")
    capture.add_argument("--input", dest="input_device", help="input device index or name substring")
    capture.add_argument("--duration", type=float, default=30.0, help="recording duration in seconds")
    capture.add_argument("--output", required=True, help="WAV path to write")
    capture.add_argument("--noise-seconds", type=float, default=5.0, help="initial noise-only seconds")
    capture.add_argument("--samplerate", type=int, default=48_000, help="sample rate")
    capture.add_argument("--channels", type=int, default=1, help="input channels")
    capture.add_argument("--blocksize", type=int, default=480, help="audio block size in frames")
    capture.set_defaults(func=cmd_capture)

    capture_script = subparsers.add_parser(
        "capture-script",
        help="record a labeled target-gate benchmark capture",
    )
    capture_script.add_argument("--input", dest="input_device", help="input device index or name substring")
    capture_script.add_argument("--output", required=True, help="WAV path to write")
    capture_script.add_argument("--segments-output", help="segment JSON path, defaults beside the WAV")
    capture_script.add_argument("--noise-seconds", type=float, default=5.0, help="initial noise-only seconds")
    capture_script.add_argument("--speech-seconds", type=float, default=5.0, help="seconds per target speech segment")
    capture_script.add_argument("--silent-seconds", type=float, default=5.0, help="seconds per target-silent segment")
    capture_script.add_argument("--repeats", type=int, default=2, help="speech/silent pair count")
    capture_script.add_argument("--samplerate", type=int, default=48_000, help="sample rate")
    capture_script.add_argument("--channels", type=int, default=1, help="input channels")
    capture_script.add_argument("--blocksize", type=int, default=480, help="audio block size in frames")
    capture_script.set_defaults(func=cmd_capture_script)

    process_file = subparsers.add_parser("process-file", help="process a WAV file through a backend")
    process_file.add_argument("--input", required=True, help="input WAV path")
    process_file.add_argument("--output", required=True, help="output WAV path")
    process_file.add_argument("--profile", help="profile path created by `rvi enroll`")
    process_file.add_argument("--backend", default="passthrough", help="backend name")
    process_file.add_argument("--blocksize", type=int, default=480, help="offline processing block size")
    process_file.add_argument("--gain-db", type=float, default=0.0, help="gain-gate gain in dB")
    process_file.add_argument("--gate-threshold-db", type=float, default=-50.0, help="gain-gate threshold in dBFS")
    process_file.add_argument("--gate-floor-db", type=float, default=-80.0, help="gain-gate closed level in dB")
    process_file.add_argument("--gate-attack-ms", type=float, default=8.0, help="gain-gate attack time")
    process_file.add_argument("--gate-release-ms", type=float, default=80.0, help="gain-gate release time")
    process_file.add_argument("--chunk-ms", type=float, default=3000.0, help="gpu-cascade chunk size")
    process_file.add_argument("--overlap-ms", type=float, default=500.0, help="gpu-cascade chunk overlap")
    process_file.add_argument("--device", default="cuda:0", help="model device for gpu-cascade")
    process_file.add_argument("--model", help="Stream-TSE model package directory")
    process_file.add_argument(
        "--gpu-no-post-enhance",
        action="store_true",
        help="disable post-separation ClearVoice enhancement",
    )
    process_file.add_argument(
        "--gpu-allow-unembedded",
        action="store_true",
        help="allow gpu-cascade without ECAPA target selection",
    )
    add_target_gate_args(process_file)
    process_file.set_defaults(func=cmd_process_file)

    bench = subparsers.add_parser("bench", help="benchmark one WAV capture across backends")
    bench.add_argument("--input", required=True, help="input WAV path")
    bench.add_argument("--profile", help="profile path created by `rvi enroll`")
    bench.add_argument(
        "--backends",
        default="passthrough,gain-gate,gpu-cascade",
        help="comma-separated backend names",
    )
    bench.add_argument("--output-dir", required=True, help="directory for processed WAVs and report JSON")
    bench.add_argument("--noise-seconds", type=float, default=5.0, help="initial noise-only seconds")
    bench.add_argument("--segments", help="optional capture-script segment JSON for labeled metrics")
    bench.add_argument("--blocksize", type=int, default=480, help="offline processing block size")
    bench.add_argument("--gain-db", type=float, default=0.0, help="gain-gate gain in dB")
    bench.add_argument("--gate-threshold-db", type=float, default=-50.0, help="gain-gate threshold in dBFS")
    bench.add_argument("--gate-floor-db", type=float, default=-80.0, help="gain-gate closed level in dB")
    bench.add_argument("--gate-attack-ms", type=float, default=8.0, help="gain-gate attack time")
    bench.add_argument("--gate-release-ms", type=float, default=80.0, help="gain-gate release time")
    bench.add_argument("--chunk-ms", type=float, default=3000.0, help="gpu-cascade chunk size")
    bench.add_argument("--overlap-ms", type=float, default=500.0, help="gpu-cascade chunk overlap")
    bench.add_argument("--device", default="cuda:0", help="model device for gpu-cascade")
    bench.add_argument("--model", help="Stream-TSE model package directory")
    bench.add_argument(
        "--gpu-no-post-enhance",
        action="store_true",
        help="disable post-separation ClearVoice enhancement",
    )
    bench.add_argument(
        "--gpu-allow-unembedded",
        action="store_true",
        help="allow gpu-cascade without ECAPA target selection",
    )
    add_target_gate_args(bench)
    bench.set_defaults(func=cmd_bench)

    analyze_activity = subparsers.add_parser(
        "analyze-activity",
        help="score target-speaker activity over a labeled capture",
    )
    analyze_activity.add_argument("--input", required=True, help="input WAV path")
    analyze_activity.add_argument("--segments", required=True, help="capture-script segment JSON")
    analyze_activity.add_argument("--profile", required=True, help="profile path with ECAPA embedding")
    analyze_activity.add_argument("--backend", default="gpu-cascade", help="backend to analyze after processing")
    analyze_activity.add_argument("--output-dir", required=True, help="directory for activity outputs")
    analyze_activity.add_argument("--blocksize", type=int, default=480, help="offline processing block size")
    analyze_activity.add_argument("--gain-db", type=float, default=0.0, help="gain-gate gain in dB")
    analyze_activity.add_argument("--gate-threshold-db", type=float, default=-50.0, help="gain-gate threshold in dBFS")
    analyze_activity.add_argument("--gate-floor-db", type=float, default=-80.0, help="gain-gate closed level in dB")
    analyze_activity.add_argument("--gate-attack-ms", type=float, default=8.0, help="gain-gate attack time")
    analyze_activity.add_argument("--gate-release-ms", type=float, default=80.0, help="gain-gate release time")
    analyze_activity.add_argument("--chunk-ms", type=float, default=3000.0, help="gpu-cascade chunk size")
    analyze_activity.add_argument("--overlap-ms", type=float, default=500.0, help="gpu-cascade chunk overlap")
    analyze_activity.add_argument("--device", default="cuda:0", help="model device")
    analyze_activity.add_argument(
        "--gpu-no-post-enhance",
        action="store_true",
        help="disable post-separation ClearVoice enhancement",
    )
    analyze_activity.add_argument(
        "--gpu-allow-unembedded",
        action="store_true",
        help="allow gpu-cascade without ECAPA target selection",
    )
    add_target_gate_args(analyze_activity)
    analyze_activity.set_defaults(func=cmd_analyze_activity)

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
    run.add_argument("--gate-attack-ms", type=float, default=8.0, help="gain-gate attack time")
    run.add_argument("--gate-release-ms", type=float, default=80.0, help="gain-gate release time")
    run.add_argument("--chunk-ms", type=float, default=3000.0, help="gpu-cascade chunk size")
    run.add_argument("--overlap-ms", type=float, default=500.0, help="gpu-cascade chunk overlap")
    run.add_argument("--device", default="cuda:0", help="model device for gpu-cascade")
    run.add_argument("--model", help="Stream-TSE model package directory")
    run.add_argument(
        "--gpu-no-post-enhance",
        action="store_true",
        help="disable post-separation ClearVoice enhancement",
    )
    run.add_argument(
        "--gpu-allow-unembedded",
        action="store_true",
        help="allow gpu-cascade without ECAPA target selection",
    )
    add_target_gate_args(run)
    run.set_defaults(func=cmd_run)

    parser.set_defaults(func=cmd_root)
    return parser


def add_device_settings_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", dest="input_device", help="input device index or name substring")
    parser.add_argument("--output", dest="output_device", help="output device index or name substring")
    parser.add_argument("--samplerate", type=int, default=44_100, help="sample rate")
    parser.add_argument("--input-channels", type=int, default=1, help="number of input channels")
    parser.add_argument("--output-channels", type=int, default=2, help="number of output channels")


def add_target_gate_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--target-gate-config", help="target gate JSON from analyze-activity")
    parser.add_argument(
        "--target-threshold",
        default="auto",
        help="target activity threshold, or auto to use config/default",
    )
    parser.add_argument("--target-window-ms", type=float, help="target activity score window")
    parser.add_argument("--target-hop-ms", type=float, help="target activity score hop")
    parser.add_argument("--target-attack-ms", type=float, help="target gate attack time")
    parser.add_argument("--target-release-ms", type=float, help="target gate release time")
    parser.add_argument("--target-hangover-ms", type=float, help="target gate hangover after active speech")
    parser.add_argument("--target-floor-db", type=float, help="target gate closed level")
    parser.add_argument("--target-energy-floor-db", type=float, help="RMS floor for activity scoring")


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


def cmd_doctor_gpu(args: argparse.Namespace) -> int:
    diagnostics = gpu_diagnostics()
    if args.json:
        print(json.dumps(diagnostics, indent=2, sort_keys=True))
        return 0

    print(f"torch:       {'yes' if diagnostics['torch_installed'] else 'no'}")
    print(f"torch ver:   {diagnostics['torch_version'] or 'unknown'}")
    print(f"cuda:        {'yes' if diagnostics['cuda_available'] else 'no'}")
    print(f"clearvoice:  {'yes' if diagnostics['clearvoice_installed'] else 'no'}")
    print(f"speechbrain: {'yes' if diagnostics['speechbrain_installed'] else 'no'}")
    devices = diagnostics.get("cuda_devices") or []
    if devices:
        for index, name in enumerate(devices):
            print(f"gpu {index}:      {name}")
    if diagnostics["missing"]:
        print("missing:     " + ", ".join(diagnostics["missing"]))
    else:
        print("missing:     none")
    return 0


def cmd_doctor_stream(args: argparse.Namespace) -> int:
    from rvi.stream_backend import stream_diagnostics

    diagnostics = stream_diagnostics(args.model)
    if args.json:
        print(json.dumps(diagnostics, indent=2, sort_keys=True))
    else:
        print(f"torch:       {'ok' if diagnostics['torch_installed'] else 'missing'}")
        print(f"safetensors: {'ok' if diagnostics['safetensors_installed'] else 'missing'}")
        print(f"model:       {'valid' if diagnostics['model_valid'] else 'invalid'}")
        if diagnostics.get("model_error"):
            print(f"model error: {diagnostics['model_error']}")
    return 0 if diagnostics["model_valid"] and not diagnostics["missing"] else 1


def cmd_latency_probe(args: argparse.Namespace) -> int:
    from rvi.stream_package import verify_model_package

    manifest = verify_model_package(args.model)
    model_delay_ms = 1000.0 * manifest.algorithmic_delay_samples / manifest.sample_rate
    print(f"model_algorithmic_delay={model_delay_ms:.2f}ms")
    if not args.device_roundtrip:
        print("device_roundtrip=not measured (add --device-roundtrip --input ... --output ...)")
        return 0
    input_device = resolve_input_device(args.input_device)
    output_device = resolve_output_device(args.output_device)
    roundtrip_ms = measure_device_roundtrip(
        input_device=input_device,
        output_device=output_device,
        samplerate=args.samplerate,
        blocksize=args.blocksize,
    )
    print(f"device_roundtrip={roundtrip_ms:.2f}ms")
    print(f"estimated_total_with_model={roundtrip_ms + model_delay_ms:.2f}ms")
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
    profile = result.profile
    if args.embedder == "ecapa":
        enrollment_audio = decode_enrollment_audio(profile)
        if enrollment_audio is None:
            raise ValueError("Unable to compute ECAPA embedding without enrollment audio.")
        print(f"Computing ECAPA speaker embedding on {args.device}.")
        embedding = compute_ecapa_embedding(
            enrollment_audio,
            samplerate=profile.enrollment_audio.samplerate if profile.enrollment_audio else args.samplerate,
            device=args.device,
        )
        profile = replace(profile, embedding=embedding)
    output = Path(args.output)
    save_voice_profile(profile, output)
    print(f"Saved profile: {output}")
    print(
        f"frames={result.frames_recorded} "
        f"version={profile.version} "
        f"rms={profile.features.rms:.5f} "
        f"peak={profile.features.peak:.5f} "
        f"dropped_blocks={result.dropped_blocks} "
        f"input_overflows={result.input_overflows}"
    )
    if profile.embedding is not None:
        print(f"embedding={profile.embedding.model} dims={profile.embedding.dimensions}")
    return 0


def cmd_profile_from_wav(args: argparse.Namespace) -> int:
    if args.start < 0:
        raise ValueError("start must be zero or greater.")
    if args.duration is not None and args.duration <= 0:
        raise ValueError("duration must be greater than zero.")

    wav = read_wav(args.input)
    start_frame = int(round(args.start * wav.samplerate))
    end_frame = wav.audio.shape[0] if args.duration is None else start_frame + int(round(args.duration * wav.samplerate))
    segment = wav.audio[start_frame:end_frame]
    if segment.shape[0] == 0:
        raise ValueError("Selected WAV segment is empty.")

    metadata = {
        "source_wav": str(args.input),
        "source_start_seconds": args.start,
        "source_duration_seconds": segment.shape[0] / float(wav.samplerate),
    }
    profile = create_voice_profile(segment, samplerate=wav.samplerate, enrollment_metadata=metadata)
    if args.embedder == "ecapa":
        print(f"Computing ECAPA speaker embedding on {args.device}.")
        embedding = compute_ecapa_embedding(segment, samplerate=wav.samplerate, device=args.device)
        profile = replace(profile, embedding=embedding)

    output = Path(args.output)
    save_voice_profile(profile, output)
    print(f"Saved profile: {output}")
    print(
        f"version={profile.version} "
        f"duration={profile.features.duration_seconds:.2f}s "
        f"rms={profile.features.rms:.5f} "
        f"embedding={'yes' if profile.embedding else 'no'}"
    )
    return 0


def cmd_capture(args: argparse.Namespace) -> int:
    if args.noise_seconds < 0:
        raise ValueError("noise-seconds must be zero or greater.")
    if args.noise_seconds > args.duration:
        raise ValueError("noise-seconds cannot exceed duration.")
    input_device = resolve_input_device(args.input_device)
    print(
        f"Recording {args.duration:.1f}s capture at {args.samplerate} Hz. "
        f"Keep the first {args.noise_seconds:.1f}s as noise-only."
    )
    print_capture_instructions(args.noise_seconds)
    result = record_audio(
        duration_seconds=args.duration,
        samplerate=args.samplerate,
        channels=args.channels,
        blocksize=args.blocksize,
        input_device=input_device,
        noise_seconds=args.noise_seconds,
        progress_callback=make_capture_progress_printer(),
    )
    output = Path(args.output)
    write_wav(output, result.audio, samplerate=args.samplerate)
    metadata = {
        "samplerate": args.samplerate,
        "channels": args.channels,
        "duration_seconds": args.duration,
        "noise_seconds": args.noise_seconds,
        "frames_recorded": result.frames_recorded,
        "dropped_blocks": result.dropped_blocks,
        "input_overflows": result.input_overflows,
        "input_device": input_device,
    }
    write_report(output.with_suffix(output.suffix + ".json"), metadata)
    print(f"Saved capture: {output}")
    print(
        f"frames={result.frames_recorded} "
        f"dropped_blocks={result.dropped_blocks} "
        f"input_overflows={result.input_overflows}"
    )
    return 0


def cmd_capture_script(args: argparse.Namespace) -> int:
    segments = build_target_gate_script(
        noise_seconds=args.noise_seconds,
        speech_seconds=args.speech_seconds,
        silent_seconds=args.silent_seconds,
        repeats=args.repeats,
    )
    duration = script_duration_seconds(segments)
    input_device = resolve_input_device(args.input_device)
    output = Path(args.output)
    segments_output = Path(args.segments_output) if args.segments_output else default_segments_path(output)

    print(f"Recording labeled target-gate capture at {args.samplerate} Hz for {duration:.1f}s.")
    print("Keep TV/music/room speakers at the same volume for every segment.")
    for segment in segments:
        print(f"  {segment.start_seconds:5.1f}-{segment.end_seconds:5.1f}s  {segment.label}: {segment.cue}")

    result = record_audio(
        duration_seconds=duration,
        samplerate=args.samplerate,
        channels=args.channels,
        blocksize=args.blocksize,
        input_device=input_device,
        phase_resolver=lambda elapsed: segment_label_at(segments, elapsed),
        progress_callback=make_script_progress_printer(segments),
    )
    write_wav(output, result.audio, samplerate=args.samplerate)
    write_segments(
        segments_output,
        segments,
        metadata={
            "wav": str(output),
            "samplerate": args.samplerate,
            "channels": args.channels,
            "frames_recorded": result.frames_recorded,
            "dropped_blocks": result.dropped_blocks,
            "input_overflows": result.input_overflows,
            "input_device": input_device,
        },
    )
    print(f"Saved capture: {output}")
    print(f"Saved segments: {segments_output}")
    print(
        f"frames={result.frames_recorded} "
        f"dropped_blocks={result.dropped_blocks} "
        f"input_overflows={result.input_overflows}"
    )
    return 0


def cmd_process_file(args: argparse.Namespace) -> int:
    wav = read_wav(args.input)
    profile = load_voice_profile(args.profile) if args.profile else None
    backend = create_configured_backend(args.backend, args, wav.samplerate, profile)
    try:
        result = process_audio_offline(
            wav.audio,
            backend,
            blocksize=args.blocksize,
            output_channels=wav.audio.shape[1],
        )
    finally:
        backend.close()
    write_wav(args.output, result.audio, samplerate=wav.samplerate)
    print(
        f"Processed {args.input} -> {args.output} "
        f"backend={args.backend} elapsed={result.elapsed_seconds:.2f}s"
    )
    if result.backend_stats:
        print(json.dumps(result.backend_stats, indent=2, sort_keys=True))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    if args.noise_seconds < 0:
        raise ValueError("noise-seconds must be zero or greater.")
    wav = read_wav(args.input)
    profile = load_voice_profile(args.profile) if args.profile else None
    segments = load_segments(args.segments) if args.segments else None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    backends = [backend.strip() for backend in args.backends.split(",") if backend.strip()]
    if not backends:
        raise ValueError("At least one backend must be provided.")

    results: list[dict[str, Any]] = []
    for backend_name in backends:
        print(f"Benchmarking backend={backend_name}")
        backend = None
        try:
            backend = create_configured_backend(backend_name, args, wav.samplerate, profile)
            processed = process_audio_offline(
                wav.audio,
                backend,
                blocksize=args.blocksize,
                output_channels=wav.audio.shape[1],
            )
            output_wav = output_dir / f"{safe_name(backend_name)}.wav"
            write_wav(output_wav, processed.audio, samplerate=wav.samplerate)
            metrics = compute_benchmark_metrics(
                backend_name=backend_name,
                input_audio=wav.audio,
                output_audio=processed.audio,
                samplerate=wav.samplerate,
                process_seconds=processed.elapsed_seconds,
                noise_seconds=args.noise_seconds,
                profile=profile,
                segments=segments,
            )
            result = metrics_as_dict(metrics)
            result["output_wav"] = str(output_wav)
            result["backend_stats"] = processed.backend_stats
            results.append(result)
            print(
                f"  rtf={metrics.real_time_factor:.2f} "
                f"noise_attenuation={metrics.noise_attenuation_db:.1f}dB "
                f"speech_rms_delta={metrics.speech_segment_rms_ratio_db:.1f}dB"
            )
            if metrics.segment_metrics is not None:
                print(
                    "  labeled: "
                    f"target_silent_attenuation={metrics.segment_metrics['target_silent_attenuation_db']:.1f}dB "
                    f"target_speech_delta={metrics.segment_metrics['target_speech_rms_delta_db']:.1f}dB "
                    f"onset_delta={metrics.segment_metrics['phrase_onset_rms_delta_db']:.1f}dB"
                )
        except Exception as exc:
            results.append({"backend": backend_name, "error": str(exc)})
            print(f"  error: {exc}", file=sys.stderr)
        finally:
            if backend is not None:
                backend.close()

    report = {
        "input": str(args.input),
        "samplerate": wav.samplerate,
        "channels": wav.audio.shape[1],
        "noise_seconds": args.noise_seconds,
        "segments": str(args.segments) if args.segments else None,
        "results": results,
    }
    report_path = output_dir / "report.json"
    write_report(report_path, report)
    print(f"Saved benchmark report: {report_path}")
    return 0


def cmd_analyze_activity(args: argparse.Namespace) -> int:
    wav = read_wav(args.input)
    segments = load_segments(args.segments)
    profile = load_voice_profile(args.profile)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    backend = create_configured_backend(args.backend, args, wav.samplerate, profile)
    try:
        processed = process_audio_offline(
            wav.audio,
            backend,
            blocksize=args.blocksize,
            output_channels=wav.audio.shape[1],
        )
    finally:
        backend.close()

    processed_wav = output_dir / "processed.wav"
    write_wav(processed_wav, processed.audio, samplerate=wav.samplerate)

    backend_config = backend_config_from_args(args, wav.samplerate)
    target_config = target_gate_config_from_backend_config(backend_config)
    scorer = EcapaTargetActivityScorer(profile, config=target_config, device=args.device)
    try:
        frames = score_target_activity(
            processed.audio,
            samplerate=wav.samplerate,
            config=target_config,
            scorer=scorer,
            segments=segments,
        )
    finally:
        scorer.close()

    suggestion = suggest_threshold(frames, default=target_config.threshold)
    threshold = backend_config.target_threshold if backend_config.target_threshold is not None else suggestion.threshold
    target_config = replace(target_config, threshold=threshold)
    frames = frames_with_threshold(frames, threshold)
    summary = label_summary(frames)

    activity_csv = output_dir / "activity.csv"
    activity_json = output_dir / "activity.json"
    config_json = output_dir / "target_gate.json"
    write_activity_csv(activity_csv, frames)
    write_report(
        activity_json,
        {
            "input": str(args.input),
            "processed_wav": str(processed_wav),
            "segments": str(args.segments),
            "backend": args.backend,
            "backend_stats": processed.backend_stats,
            "suggestion": asdict(suggestion),
            "threshold": threshold,
            "config": asdict(target_config),
            "labels": summary,
            "frames": activity_frames_as_dicts(frames),
        },
    )
    save_target_gate_config(
        config_json,
        target_config,
        summary={
            "input": str(args.input),
            "segments": str(args.segments),
            "backend": args.backend,
            "suggestion": asdict(suggestion),
            "labels": summary,
        },
    )

    print(f"Processed WAV: {processed_wav}")
    print(f"Suggested target threshold: {suggestion.threshold:.3f}")
    print(f"Using target threshold: {threshold:.3f}")
    for label in (TARGET_SPEECH, TARGET_SILENT):
        if label in summary:
            print(
                f"{label}: windows={summary[label]['windows']} "
                f"score_mean={summary[label]['score_mean']:.3f} "
                f"active_ratio={summary[label]['active_ratio']:.2f}"
            )
    print(f"Saved activity CSV: {activity_csv}")
    print(f"Saved activity JSON: {activity_json}")
    print(f"Saved target gate config: {config_json}")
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
    if backend_name in {
        "target-speaker",
        "target-speaker-experimental",
        "gpu-cascade",
        "gpu-cascade-gate",
        "gpu-hybrid",
        "gpu-hybrid-gate",
        "gpu-cascade-target-gate",
        "gpu-target-gate",
        "target-gate",
        "stream-tse",
    } and profile is None:
        raise ValueError(f"The {backend_name} backend requires --profile.")

    config = backend_config_from_args(args, args.samplerate)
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
            print(format_stats(merged_pipeline_stats(pipeline, backend)), flush=True)
    finally:
        pipeline.stop()
        print(format_stats(merged_pipeline_stats(pipeline, backend)))
        print("Stopped.")
    return 0


def backend_config_from_args(args: argparse.Namespace, samplerate: int) -> BackendConfig:
    return BackendConfig(
        gain_db=getattr(args, "gain_db", 0.0),
        gate_threshold_db=getattr(args, "gate_threshold_db", -50.0),
        gate_floor_db=getattr(args, "gate_floor_db", -80.0),
        gate_attack_ms=getattr(args, "gate_attack_ms", 8.0),
        gate_release_ms=getattr(args, "gate_release_ms", 80.0),
        samplerate=samplerate,
        blocksize=getattr(args, "blocksize", 480),
        chunk_ms=getattr(args, "chunk_ms", 3000.0),
        overlap_ms=getattr(args, "overlap_ms", 500.0),
        device=getattr(args, "device", "cuda:0"),
        gpu_require_embedding=not getattr(args, "gpu_allow_unembedded", False),
        gpu_post_enhance=not getattr(args, "gpu_no_post_enhance", False),
        target_gate_config=getattr(args, "target_gate_config", None),
        target_threshold=parse_target_threshold(getattr(args, "target_threshold", "auto")),
        target_window_ms=getattr(args, "target_window_ms", None),
        target_hop_ms=getattr(args, "target_hop_ms", None),
        target_attack_ms=getattr(args, "target_attack_ms", None),
        target_release_ms=getattr(args, "target_release_ms", None),
        target_hangover_ms=getattr(args, "target_hangover_ms", None),
        target_floor_db=getattr(args, "target_floor_db", None),
        target_energy_floor_db=getattr(args, "target_energy_floor_db", None),
        model_path=getattr(args, "model", None),
    )


def create_configured_backend(
    backend_name: str,
    args: argparse.Namespace,
    samplerate: int,
    profile: Any,
) -> Any:
    config = backend_config_from_args(args, samplerate)
    return create_backend(backend_name, config=config, profile=profile)


def parse_target_threshold(value: str | float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() == "auto":
        return None
    threshold = float(value)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("target-threshold must be between 0 and 1, or auto.")
    return threshold


def merged_pipeline_stats(pipeline: RealTimePipeline, backend: Any) -> dict[str, float | int]:
    stats = dict(pipeline.stats.snapshot())
    backend_snapshot = getattr(backend, "stats_snapshot", None)
    if callable(backend_snapshot):
        stats.update(backend_snapshot())
    return stats


def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in {"-", "_"} else "_" for character in value)


def measure_device_roundtrip(
    *,
    input_device: int | None,
    output_device: int | None,
    samplerate: int,
    blocksize: int,
) -> float:
    from rvi.audio import import_sounddevice

    sd = import_sounddevice()
    duration_frames = samplerate * 2
    chirp_frames = max(1, int(round(0.04 * samplerate)))
    t = np.arange(chirp_frames, dtype=np.float32) / samplerate
    chirp = (0.25 * np.sin(2 * np.pi * (500.0 * t + 3000.0 * t * t / 0.08))).astype(np.float32)
    emitted = np.zeros(duration_frames, dtype=np.float32)
    emitted[blocksize : blocksize + chirp_frames] = chirp
    recorded = np.zeros(duration_frames, dtype=np.float32)
    cursor = 0

    def callback(indata, outdata, frames, _time, _status):
        nonlocal cursor
        end = min(cursor + frames, duration_frames)
        count = end - cursor
        outdata.fill(0.0)
        if count:
            outdata[:count, 0] = emitted[cursor:end]
            recorded[cursor:end] = indata[:count].mean(axis=1)
        cursor = end

    with sd.Stream(
        device=(input_device, output_device),
        samplerate=samplerate,
        blocksize=blocksize,
        channels=(1, 1),
        dtype="float32",
        callback=callback,
    ):
        deadline = time.monotonic() + 2.5
        while cursor < duration_frames and time.monotonic() < deadline:
            time.sleep(0.02)
    correlation = np.correlate(recorded, chirp, mode="valid")
    detected = int(np.argmax(np.abs(correlation)))
    emitted_at = blocksize
    if detected <= emitted_at:
        raise RuntimeError("Loopback chirp was not detected after emission; check the selected loopback input.")
    return 1000.0 * (detected - emitted_at) / samplerate


def print_capture_instructions(noise_seconds: float) -> None:
    if noise_seconds > 0:
        print(f"NOISE ONLY for {noise_seconds:.1f}s. Do not talk yet.")
    else:
        print("START TALKING NOW.")


def make_capture_progress_printer() -> Any:
    voice_started = False

    def print_capture_progress(elapsed_seconds: float, phase: str) -> None:
        nonlocal voice_started
        if phase == "noise":
            print(f"[{elapsed_seconds:5.1f}s] noise only", flush=True)
        elif phase == "voice":
            if not voice_started:
                print(f"[{elapsed_seconds:5.1f}s] START TALKING NOW", flush=True)
                voice_started = True
            else:
                print(f"[{elapsed_seconds:5.1f}s] speaking", flush=True)
        elif phase == "recording":
            print(f"[{elapsed_seconds:5.1f}s] recording", flush=True)
        elif phase == "done":
            print(f"[{elapsed_seconds:5.1f}s] capture complete", flush=True)

    return print_capture_progress


def make_script_progress_printer(segments: Any) -> Any:
    last_phase: str | None = None

    def print_script_progress(elapsed_seconds: float, phase: str) -> None:
        nonlocal last_phase
        if phase == "done":
            print(f"[{elapsed_seconds:5.1f}s] capture complete", flush=True)
            return
        segment = segment_at(segments, elapsed_seconds)
        if segment is not None and phase != last_phase:
            print(f"[{elapsed_seconds:5.1f}s] {segment.cue}", flush=True)
            last_phase = phase
            return
        if phase == TARGET_SPEECH:
            print(f"[{elapsed_seconds:5.1f}s] keep speaking", flush=True)
        elif phase == TARGET_SILENT:
            print(f"[{elapsed_seconds:5.1f}s] stay silent", flush=True)
        else:
            print(f"[{elapsed_seconds:5.1f}s] {phase}", flush=True)

    return print_script_progress


if __name__ == "__main__":
    raise SystemExit(main())
