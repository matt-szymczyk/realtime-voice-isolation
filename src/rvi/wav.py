from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rvi.profile import ensure_2d_float32


@dataclass(frozen=True, slots=True)
class WavData:
    audio: np.ndarray
    samplerate: int


def read_wav(path: str | Path) -> WavData:
    path = Path(path)
    with wave.open(str(path), "rb") as handle:
        if handle.getcomptype() != "NONE":
            raise ValueError(f"{path} uses unsupported WAV compression {handle.getcomptype()!r}.")
        channels = handle.getnchannels()
        samplerate = handle.getframerate()
        sample_width = handle.getsampwidth()
        frames = handle.getnframes()
        raw = handle.readframes(frames)

    if sample_width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        samples = _decode_pcm24(raw)
    elif sample_width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"{path} uses unsupported WAV sample width {sample_width}.")

    return WavData(audio=samples.reshape(-1, channels).astype(np.float32, copy=False), samplerate=samplerate)


def write_wav(path: str | Path, audio: np.ndarray, *, samplerate: int) -> None:
    if samplerate <= 0:
        raise ValueError("samplerate must be greater than zero.")
    audio = ensure_2d_float32(audio)
    pcm16 = np.round(np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2", copy=False)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(audio.shape[1])
        handle.setsampwidth(2)
        handle.setframerate(samplerate)
        handle.writeframes(pcm16.tobytes())


def _decode_pcm24(raw: bytes) -> np.ndarray:
    data = np.frombuffer(raw, dtype=np.uint8)
    if len(data) % 3 != 0:
        raise ValueError("Invalid 24-bit PCM byte length.")
    triplets = data.reshape(-1, 3).astype(np.int32)
    values = triplets[:, 0] | (triplets[:, 1] << 8) | (triplets[:, 2] << 16)
    values = np.where(values & 0x800000, values | ~0xFFFFFF, values)
    return values.astype(np.float32) / 8388608.0
