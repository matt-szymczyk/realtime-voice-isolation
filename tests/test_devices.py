import sys
from types import SimpleNamespace

from rvi.devices import (
    AudioDevice,
    check_audio_settings,
    clean_device_text,
    default_devices,
    format_device_table,
)


class InputOutputPair:
    def __init__(self, input_device: int, output_device: int) -> None:
        self._values = (input_device, output_device)

    def __iter__(self):
        return iter(self._values)


def test_default_devices_handles_sounddevice_pair(monkeypatch) -> None:
    fake_sounddevice = SimpleNamespace(default=SimpleNamespace(device=InputOutputPair(1, 7)))
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)

    assert default_devices() == (1, 7)


def test_check_audio_settings_delegates_to_sounddevice(monkeypatch) -> None:
    calls = []

    def check_input_settings(**kwargs):
        calls.append(("input", kwargs))

    def check_output_settings(**kwargs):
        calls.append(("output", kwargs))

    fake_sounddevice = SimpleNamespace(
        check_input_settings=check_input_settings,
        check_output_settings=check_output_settings,
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)

    result = check_audio_settings(
        input_device=1,
        output_device=7,
        samplerate=44_100,
        input_channels=1,
        output_channels=2,
    )

    assert result.input_device == 1
    assert result.output_device == 7
    assert calls == [
        (
            "input",
            {"device": 1, "samplerate": 44_100, "channels": 1, "dtype": "float32"},
        ),
        (
            "output",
            {"device": 7, "samplerate": 44_100, "channels": 2, "dtype": "float32"},
        ),
    ]


def test_device_table_cleans_control_characters() -> None:
    device = AudioDevice(
        index=1,
        name="Microphone\r\nName",
        hostapi="Host\tAPI",
        max_input_channels=1,
        max_output_channels=0,
        default_samplerate=44_100,
    )

    table = format_device_table([device])

    assert "Microphone Name" in table
    assert "Host API" in table


def test_clean_device_text_collapses_whitespace() -> None:
    assert clean_device_text("Headset\r\n Microphone\tName") == "Headset Microphone Name"
