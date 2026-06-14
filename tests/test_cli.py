import json
import sys
from types import SimpleNamespace

import numpy as np

import rvi.cli as cli
from rvi.backends import PassthroughBackend
from rvi.profile import SpeakerEmbedding, load_voice_profile
from rvi.wav import read_wav, write_wav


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
    assert loaded.version == 2
    assert loaded.enrollment_audio is not None
    assert loaded.features.duration_seconds == 0.02
    assert loaded.features.rms > 0


def test_capture_command_writes_wav_metadata_and_cues(monkeypatch, tmp_path, capsys) -> None:
    capture_path = tmp_path / "room.wav"

    class FakeInputStream:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def __enter__(self):
            callback = self.kwargs["callback"]
            frames = self.kwargs["blocksize"]
            channels = self.kwargs["channels"]
            audio = np.full((frames, channels), 0.2, dtype=np.float32)
            for _ in range(3):
                callback(audio, frames, None, None)
            return self

        def __exit__(self, _exc_type, _exc, _traceback) -> None:
            return None

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(InputStream=FakeInputStream))

    exit_code = cli.main(
        [
            "capture",
            "--duration",
            "0.02",
            "--noise-seconds",
            "0.01",
            "--samplerate",
            "1000",
            "--blocksize",
            "10",
            "--output",
            str(capture_path),
        ]
    )

    assert exit_code == 0
    wav = read_wav(capture_path)
    assert wav.samplerate == 1000
    assert wav.audio.shape == (20, 1)
    metadata = json.loads(capture_path.with_suffix(".wav.json").read_text(encoding="utf-8"))
    assert metadata["noise_seconds"] == 0.01
    output = capsys.readouterr().out
    assert "NOISE ONLY" in output
    assert "START TALKING NOW" in output
    assert "capture complete" in output


def test_process_file_command_writes_output(tmp_path) -> None:
    input_path = tmp_path / "input.wav"
    output_path = tmp_path / "output.wav"
    audio = np.linspace(-0.2, 0.2, 32, dtype=np.float32).reshape(-1, 1)
    write_wav(input_path, audio, samplerate=16_000)

    exit_code = cli.main(
        [
            "process-file",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--backend",
            "passthrough",
            "--blocksize",
            "8",
        ]
    )

    assert exit_code == 0
    processed = read_wav(output_path)
    np.testing.assert_allclose(processed.audio, audio, atol=1 / 32768)


def test_profile_from_wav_creates_embedded_profile(monkeypatch, tmp_path) -> None:
    input_path = tmp_path / "voice.wav"
    output_path = tmp_path / "profile.rvi"
    audio = np.ones((100, 1), dtype=np.float32) * 0.1
    write_wav(input_path, audio, samplerate=100)

    monkeypatch.setattr(
        cli,
        "compute_ecapa_embedding",
        lambda _audio, *, samplerate, device: SpeakerEmbedding(
            model="fake",
            device=device,
            samplerate=samplerate,
            dimensions=2,
            vector=[0.1, 0.2],
        ),
    )

    exit_code = cli.main(
        [
            "profile-from-wav",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--start",
            "0.2",
            "--duration",
            "0.5",
        ]
    )

    assert exit_code == 0
    profile = load_voice_profile(output_path)
    assert profile.version == 2
    assert profile.features.duration_seconds == 0.5
    assert profile.enrollment_audio is not None
    assert profile.embedding is not None
    assert profile.embedding.model == "fake"


def test_bench_writes_report_and_keeps_backend_errors(monkeypatch, tmp_path) -> None:
    input_path = tmp_path / "input.wav"
    output_dir = tmp_path / "bench"
    profile_path = tmp_path / "profile.rvi"
    audio = np.ones((100, 1), dtype=np.float32) * 0.05
    write_wav(input_path, audio, samplerate=100)

    from rvi.profile import create_voice_profile, save_voice_profile

    save_voice_profile(create_voice_profile(audio, samplerate=100), profile_path)

    def fake_create_backend(name, **_kwargs):
        if name == "gpu-cascade":
            raise RuntimeError("missing gpu stack")
        return PassthroughBackend()

    monkeypatch.setattr(cli, "create_backend", fake_create_backend)

    exit_code = cli.main(
        [
            "bench",
            "--input",
            str(input_path),
            "--profile",
            str(profile_path),
            "--backends",
            "passthrough,gpu-cascade",
            "--output-dir",
            str(output_dir),
            "--noise-seconds",
            "0.5",
            "--blocksize",
            "10",
        ]
    )

    assert exit_code == 0
    report = json.loads((output_dir / "report.json").read_text(encoding="utf-8"))
    assert report["results"][0]["backend"] == "passthrough"
    assert (output_dir / "passthrough.wav").exists()
    assert report["results"][1] == {"backend": "gpu-cascade", "error": "missing gpu stack"}


def test_doctor_gpu_json(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli,
        "gpu_diagnostics",
        lambda: {
            "torch_installed": True,
            "torch_version": "test",
            "cuda_available": True,
            "cuda_device_count": 1,
            "cuda_devices": ["RTX 4090"],
            "clearvoice_installed": False,
            "speechbrain_installed": True,
            "missing": ["clearvoice"],
        },
    )

    exit_code = cli.main(["doctor-gpu", "--json"])

    assert exit_code == 0
    diagnostics = json.loads(capsys.readouterr().out)
    assert diagnostics["cuda_devices"] == ["RTX 4090"]


def test_capture_progress_prints_start_talking_once(capsys) -> None:
    progress = cli.make_capture_progress_printer()

    progress(0.0, "noise")
    progress(5.0, "voice")
    progress(6.0, "voice")
    progress(7.0, "voice")
    progress(8.0, "done")

    output = capsys.readouterr().out
    assert output.count("START TALKING NOW") == 1
    assert output.count("speaking") == 2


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
