import sys
from types import SimpleNamespace

import numpy as np

from rvi.profile import create_voice_profile, load_voice_profile, record_enrollment, save_voice_profile


def test_profile_round_trips(tmp_path) -> None:
    audio = np.linspace(-0.5, 0.5, 48_000, dtype=np.float32).reshape(-1, 1)
    profile = create_voice_profile(audio, samplerate=48_000)
    path = tmp_path / "profile.rvi"

    save_voice_profile(profile, path)
    loaded = load_voice_profile(path)

    assert loaded.version == profile.version
    assert loaded.samplerate == 48_000
    assert loaded.channels == 1
    assert loaded.features.rms > 0


def test_profile_handles_empty_audio() -> None:
    profile = create_voice_profile(np.zeros((0, 1), dtype=np.float32), samplerate=48_000)

    assert profile.features.rms == 0.0
    assert profile.features.peak == 0.0
    assert profile.features.duration_seconds == 0.0


def test_record_enrollment_captures_blocks_from_input_stream(monkeypatch) -> None:
    class FakeInputStream:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def __enter__(self):
            callback = self.kwargs["callback"]
            frames = self.kwargs["blocksize"]
            channels = self.kwargs["channels"]
            for block_index in range(4):
                t = (np.arange(frames, dtype=np.float32) + block_index * frames) / 1000.0
                audio = (0.25 * np.sin(2.0 * np.pi * 120.0 * t)).reshape(frames, 1)
                if channels > 1:
                    audio = np.repeat(audio, channels, axis=1)
                callback(audio.astype(np.float32), frames, None, None)
            return self

        def __exit__(self, _exc_type, _exc, _traceback) -> None:
            return None

    fake_sounddevice = SimpleNamespace(InputStream=FakeInputStream)
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)

    result = record_enrollment(
        duration_seconds=0.02,
        samplerate=1000,
        channels=1,
        blocksize=10,
        input_device=3,
    )

    assert result.frames_recorded == 20
    assert result.dropped_blocks == 0
    assert result.input_overflows == 0
    assert result.profile.features.rms > 0
    assert result.profile.enrollment["input_device"] == 3
