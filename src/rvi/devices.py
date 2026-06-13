from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Iterable


@dataclass(frozen=True, slots=True)
class AudioDevice:
    index: int
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float


@dataclass(frozen=True, slots=True)
class AudioSettingsCheck:
    input_device: int | None
    output_device: int | None
    samplerate: int
    input_channels: int
    output_channels: int


def list_audio_devices() -> list[AudioDevice]:
    sd = import_sounddevice()
    hostapis = sd.query_hostapis()
    devices: list[AudioDevice] = []
    for index, device in enumerate(sd.query_devices()):
        hostapi_name = hostapis[device["hostapi"]]["name"]
        devices.append(
            AudioDevice(
                index=index,
                name=clean_device_text(device["name"]),
                hostapi=clean_device_text(hostapi_name),
                max_input_channels=int(device["max_input_channels"]),
                max_output_channels=int(device["max_output_channels"]),
                default_samplerate=float(device["default_samplerate"]),
            )
        )
    return devices


def format_device_table(devices: Iterable[AudioDevice]) -> str:
    rows = list(devices)
    if not rows:
        return "No audio devices reported by PortAudio."

    headers = ("idx", "in", "out", "rate", "host API", "name")
    table_rows = [
        (
            str(device.index),
            str(device.max_input_channels),
            str(device.max_output_channels),
            str(int(device.default_samplerate)),
            clean_device_text(device.hostapi),
            clean_device_text(device.name),
        )
        for device in rows
    ]
    widths = [
        max(len(headers[col]), *(len(row[col]) for row in table_rows))
        for col in range(len(headers))
    ]
    lines = [
        "  ".join(headers[col].ljust(widths[col]) for col in range(len(headers))),
        "  ".join("-" * widths[col] for col in range(len(headers))),
    ]
    for row in table_rows:
        lines.append("  ".join(row[col].ljust(widths[col]) for col in range(len(headers))))
    return "\n".join(lines)


def devices_as_json(devices: Iterable[AudioDevice]) -> str:
    return json.dumps([asdict(device) for device in devices], indent=2)


def resolve_input_device(selector: str | None) -> int | None:
    if selector is None:
        return None
    return resolve_device(selector, require_input=True)


def resolve_output_device(selector: str | None) -> int | None:
    if selector is None:
        return None
    return resolve_device(selector, require_output=True)


def check_audio_settings(
    *,
    input_device: int | None,
    output_device: int | None,
    samplerate: int,
    input_channels: int,
    output_channels: int,
) -> AudioSettingsCheck:
    if samplerate <= 0:
        raise ValueError("samplerate must be greater than zero.")
    if input_channels <= 0 or output_channels <= 0:
        raise ValueError("input and output channel counts must be greater than zero.")

    sd = import_sounddevice()
    sd.check_input_settings(
        device=input_device,
        samplerate=samplerate,
        channels=input_channels,
        dtype="float32",
    )
    sd.check_output_settings(
        device=output_device,
        samplerate=samplerate,
        channels=output_channels,
        dtype="float32",
    )
    return AudioSettingsCheck(
        input_device=input_device,
        output_device=output_device,
        samplerate=samplerate,
        input_channels=input_channels,
        output_channels=output_channels,
    )


def resolve_device(
    selector: str,
    *,
    require_input: bool = False,
    require_output: bool = False,
) -> int:
    selector = selector.strip()
    devices = list_audio_devices()
    if selector.isdigit():
        index = int(selector)
        matches = [device for device in devices if device.index == index]
    else:
        lowered = selector.casefold()
        matches = [device for device in devices if lowered in device.name.casefold()]

    if require_input:
        matches = [device for device in matches if device.max_input_channels > 0]
    if require_output:
        matches = [device for device in matches if device.max_output_channels > 0]

    if not matches:
        direction = "input" if require_input else "output" if require_output else "audio"
        raise ValueError(f"No {direction} device matched {selector!r}. Run `rvi list-devices`.")
    if len(matches) > 1:
        summary = ", ".join(f"{device.index}: {device.name}" for device in matches[:8])
        raise ValueError(f"Device selector {selector!r} is ambiguous: {summary}.")
    return matches[0].index


def default_devices() -> tuple[int | None, int | None]:
    sd = import_sounddevice()
    default = sd.default.device
    if default is None:
        return None, None
    try:
        input_default, output_default = list(default)
    except TypeError:
        return default, default
    else:
        input_device = input_default if input_default != -1 else None
        output_device = output_default if output_default != -1 else None
        return input_device, output_device


def clean_device_text(value: object) -> str:
    return " ".join(str(value).split())


def import_sounddevice() -> Any:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "The sounddevice package is required for audio device access. "
            "Install the project with `python -m pip install -e .`."
        ) from exc
    return sd
