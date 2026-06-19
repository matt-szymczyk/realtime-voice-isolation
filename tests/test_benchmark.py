import json

import numpy as np

from rvi.backends import PassthroughBackend
from rvi.benchmark import compute_benchmark_metrics, process_audio_offline, write_report
from rvi.segments import CaptureSegment, TARGET_SILENT, TARGET_SPEECH
from rvi.wav import read_wav, write_wav


def test_wav_round_trip(tmp_path) -> None:
    path = tmp_path / "sample.wav"
    audio = np.array([[0.0], [0.25], [-0.25], [0.9]], dtype=np.float32)

    write_wav(path, audio, samplerate=16_000)
    loaded = read_wav(path)

    assert loaded.samplerate == 16_000
    np.testing.assert_allclose(loaded.audio, audio, atol=2 / 32768)


def test_process_audio_offline_passthrough() -> None:
    audio = np.linspace(-0.5, 0.5, 100, dtype=np.float32).reshape(-1, 1)

    result = process_audio_offline(audio, PassthroughBackend(), blocksize=32)

    assert result.elapsed_seconds >= 0
    np.testing.assert_array_equal(result.audio, audio)


def test_benchmark_metrics_noise_attenuation() -> None:
    input_audio = np.ones((100, 1), dtype=np.float32) * 0.2
    output_audio = input_audio.copy()
    output_audio[:50] *= 0.1

    metrics = compute_benchmark_metrics(
        backend_name="test",
        input_audio=input_audio,
        output_audio=output_audio,
        samplerate=100,
        process_seconds=0.5,
        noise_seconds=0.5,
    )

    assert metrics.real_time_factor == 0.5
    assert metrics.noise_attenuation_db > 19.0
    assert metrics.output_clipped_samples == 0


def test_benchmark_metrics_include_labeled_segments() -> None:
    input_audio = np.ones((200, 1), dtype=np.float32) * 0.2
    output_audio = input_audio.copy()
    output_audio[:100] *= 0.1
    segments = [
        CaptureSegment(TARGET_SILENT, 0.0, 1.0),
        CaptureSegment(TARGET_SPEECH, 1.0, 2.0),
    ]

    metrics = compute_benchmark_metrics(
        backend_name="test",
        input_audio=input_audio,
        output_audio=output_audio,
        samplerate=100,
        process_seconds=0.5,
        noise_seconds=0.5,
        segments=segments,
    )

    assert metrics.segment_metrics is not None
    assert metrics.segment_metrics["target_silent_attenuation_db"] > 19.0
    assert abs(metrics.segment_metrics["target_speech_rms_delta_db"]) < 0.1


def test_write_report(tmp_path) -> None:
    path = tmp_path / "report.json"

    write_report(path, {"ok": True})

    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True}
