import sys
from types import SimpleNamespace

import numpy as np

import rvi.cli as cli
from rvi.profile import load_voice_profile


def test_timed_run_returns_success_without_live_audio(monkeypatch) -> None:
    events = []

    class FakePipeline:
        def __init__(self, **_kwargs) -> None:
            self.stats = SimpleNamespace(snapshot=lambda: stats_snapshot())

        def start(self) -> None:
            events.append("start")

        def stop(self) -> None:
            events.append("stop")

    monkeypatch.setattr(cli, "resolve_input_device", lambda _selector: 1)
    monkeypatch.setattr(cli, "resolve_output_device", lambda _selector: 7)
    monkeypatch.setattr(cli, "create_backend", lambda *_args, **_kwargs: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(cli, "RealTimePipeline", FakePipeline)

    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "run",
            "--input",
            "1",
            "--output",
            "7",
            "--backend",
            "passthrough",
            "--duration",
            "0.001",
            "--report-interval",
            "0.001",
        ]
    )

    assert args.func(args) == 0
    assert events == ["start", "stop"]


def test_enroll_command_writes_loadable_profile(monkeypatch, tmp_path) -> None:
    profile_path = tmp_path / "synthetic.rvi"

    class FakeInputStream:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def __enter__(self):
            callback = self.kwargs["callback"]
            frames = self.kwargs["blocksize"]
            channels = self.kwargs["channels"]
            audio = np.full((frames, channels), 0.1, dtype=np.float32)
            for _ in range(3):
                callback(audio, frames, None, None)
            return self

        def __exit__(self, _exc_type, _exc, _traceback) -> None:
            return None

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(InputStream=FakeInputStream))

    exit_code = cli.main(
        [
            "enroll",
            "--duration",
            "0.02",
            "--samplerate",
            "1000",
            "--blocksize",
            "10",
            "--output",
            str(profile_path),
        ]
    )

    assert exit_code == 0
    loaded = load_voice_profile(profile_path)
    assert loaded.samplerate == 1000
    assert loaded.features.duration_seconds == 0.02
    assert loaded.features.rms > 0


def stats_snapshot() -> dict[str, float | int]:
    return {
        "elapsed_seconds": 0.1,
        "average_end_to_end_ms": 1.0,
        "max_end_to_end_ms": 2.0,
        "average_process_ms": 0.1,
        "underruns": 0,
        "overruns": 0,
        "input_queue_drops": 0,
        "output_queue_drops": 0,
        "dropped_frames": 0,
        "frames_in": 480,
        "frames_out": 480,
    }
