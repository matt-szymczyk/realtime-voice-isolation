from __future__ import annotations

import json
import queue
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


PROFILE_VERSION = 1


@dataclass(frozen=True, slots=True)
class VoiceFeatures:
    rms: float
    peak: float
    zero_crossing_rate: float
    mean_abs: float
    duration_seconds: float


@dataclass(frozen=True, slots=True)
class VoiceProfile:
    version: int
    created_at: str
    samplerate: int
    channels: int
    features: VoiceFeatures
    enrollment: dict[str, Any]


@dataclass(frozen=True, slots=True)
class EnrollmentResult:
    profile: VoiceProfile
    frames_recorded: int
    dropped_blocks: int
    input_overflows: int


def create_voice_profile(
    audio: np.ndarray,
    *,
    samplerate: int,
    enrollment_metadata: dict[str, Any] | None = None,
) -> VoiceProfile:
    audio = ensure_2d_float32(audio)
    mono = audio.mean(axis=1)
    duration = len(audio) / float(samplerate) if samplerate > 0 else 0.0
    features = VoiceFeatures(
        rms=rms(mono),
        peak=float(np.max(np.abs(mono))) if len(mono) else 0.0,
        zero_crossing_rate=zero_crossing_rate(mono),
        mean_abs=float(np.mean(np.abs(mono))) if len(mono) else 0.0,
        duration_seconds=duration,
    )
    return VoiceProfile(
        version=PROFILE_VERSION,
        created_at=datetime.now(UTC).isoformat(),
        samplerate=samplerate,
        channels=audio.shape[1],
        features=features,
        enrollment=enrollment_metadata or {},
    )


def save_voice_profile(profile: VoiceProfile, path: str | Path) -> None:
    payload = asdict(profile)
    payload["format"] = "rvi.voice-profile"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_voice_profile(path: str | Path) -> VoiceProfile:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != "rvi.voice-profile":
        raise ValueError(f"{path} is not an RVI voice profile.")
    if payload.get("version") != PROFILE_VERSION:
        raise ValueError(
            f"Unsupported voice profile version {payload.get('version')!r}; "
            f"expected {PROFILE_VERSION}."
        )
    features = VoiceFeatures(**payload["features"])
    return VoiceProfile(
        version=int(payload["version"]),
        created_at=str(payload["created_at"]),
        samplerate=int(payload["samplerate"]),
        channels=int(payload["channels"]),
        features=features,
        enrollment=dict(payload.get("enrollment") or {}),
    )


def record_enrollment(
    *,
    duration_seconds: float,
    samplerate: int,
    channels: int,
    blocksize: int,
    input_device: int | None = None,
) -> EnrollmentResult:
    if duration_seconds <= 0:
        raise ValueError("Enrollment duration must be greater than zero.")
    if samplerate <= 0:
        raise ValueError("samplerate must be greater than zero.")
    if channels <= 0:
        raise ValueError("channels must be greater than zero.")
    if blocksize <= 0:
        raise ValueError("blocksize must be greater than zero.")

    sd = import_sounddevice()
    blocks: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
    dropped_blocks = 0
    input_overflows = 0

    def callback(indata: np.ndarray, frames: int, _time: Any, status: Any) -> None:
        nonlocal dropped_blocks, input_overflows
        if getattr(status, "input_overflow", False):
            input_overflows += 1
        try:
            blocks.put_nowait(indata.copy())
        except queue.Full:
            dropped_blocks += 1

    started = time.perf_counter()
    deadline = started + duration_seconds
    recorded: list[np.ndarray] = []

    with sd.InputStream(
        device=input_device,
        channels=channels,
        samplerate=samplerate,
        blocksize=blocksize,
        dtype="float32",
        callback=callback,
    ):
        while time.perf_counter() < deadline:
            timeout = max(0.01, min(0.2, deadline - time.perf_counter()))
            try:
                recorded.append(blocks.get(timeout=timeout))
            except queue.Empty:
                continue

    while True:
        try:
            recorded.append(blocks.get_nowait())
        except queue.Empty:
            break

    if recorded:
        audio = np.concatenate(recorded, axis=0)
    else:
        audio = np.zeros((0, channels), dtype=np.float32)

    target_frames = int(round(duration_seconds * samplerate))
    audio = audio[:target_frames]
    metadata = {
        "duration_requested_seconds": duration_seconds,
        "input_device": input_device,
        "blocksize": blocksize,
        "dropped_blocks": dropped_blocks,
        "input_overflows": input_overflows,
    }
    profile = create_voice_profile(audio, samplerate=samplerate, enrollment_metadata=metadata)
    return EnrollmentResult(
        profile=profile,
        frames_recorded=int(audio.shape[0]),
        dropped_blocks=dropped_blocks,
        input_overflows=input_overflows,
    )


def ensure_2d_float32(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        return audio.reshape(-1, 1)
    if audio.ndim != 2:
        raise ValueError(f"Expected mono or channel-major audio array, got shape {audio.shape}.")
    return audio


def rms(audio: np.ndarray) -> float:
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio), dtype=np.float64)))


def zero_crossing_rate(audio: np.ndarray) -> float:
    if len(audio) < 2:
        return 0.0
    signs = np.signbit(audio)
    return float(np.count_nonzero(signs[1:] != signs[:-1]) / (len(audio) - 1))


def import_sounddevice() -> Any:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "The sounddevice package is required for live audio. "
            "Install the project with `python -m pip install -e .`."
        ) from exc
    return sd
