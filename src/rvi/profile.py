from __future__ import annotations

import json
import queue
import time
from base64 import b64decode, b64encode
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


PROFILE_FORMAT = "rvi.voice-profile"
PROFILE_VERSION = 2
ENROLLMENT_AUDIO_SAMPLERATE = 16_000


@dataclass(frozen=True, slots=True)
class VoiceFeatures:
    rms: float
    peak: float
    zero_crossing_rate: float
    mean_abs: float
    duration_seconds: float


@dataclass(frozen=True, slots=True)
class VoiceEnrollmentAudio:
    samplerate: int
    channels: int
    sample_count: int
    encoding: str
    data: str


@dataclass(frozen=True, slots=True)
class SpeakerEmbedding:
    model: str
    device: str
    samplerate: int
    dimensions: int
    vector: list[float]


@dataclass(frozen=True, slots=True)
class VoiceProfile:
    version: int
    created_at: str
    samplerate: int
    channels: int
    features: VoiceFeatures
    enrollment: dict[str, Any]
    enrollment_audio: VoiceEnrollmentAudio | None = None
    embedding: SpeakerEmbedding | None = None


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
    store_enrollment_audio: bool = True,
    embedding: SpeakerEmbedding | None = None,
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
        enrollment_audio=(
            encode_enrollment_audio(mono, samplerate=samplerate) if store_enrollment_audio else None
        ),
        embedding=embedding,
    )


def save_voice_profile(profile: VoiceProfile, path: str | Path) -> None:
    payload = asdict(profile)
    payload["format"] = PROFILE_FORMAT
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_voice_profile(path: str | Path) -> VoiceProfile:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != PROFILE_FORMAT:
        raise ValueError(f"{path} is not an RVI voice profile.")
    version = int(payload.get("version", 1))
    if version not in {1, PROFILE_VERSION}:
        raise ValueError(
            f"Unsupported voice profile version {payload.get('version')!r}; "
            f"expected 1 or {PROFILE_VERSION}."
        )
    features = VoiceFeatures(**payload["features"])
    enrollment_audio_payload = payload.get("enrollment_audio")
    embedding_payload = payload.get("embedding")
    return VoiceProfile(
        version=version,
        created_at=str(payload["created_at"]),
        samplerate=int(payload["samplerate"]),
        channels=int(payload["channels"]),
        features=features,
        enrollment=dict(payload.get("enrollment") or {}),
        enrollment_audio=(
            VoiceEnrollmentAudio(**enrollment_audio_payload) if enrollment_audio_payload else None
        ),
        embedding=SpeakerEmbedding(**embedding_payload) if embedding_payload else None,
    )


def encode_enrollment_audio(audio: np.ndarray, *, samplerate: int) -> VoiceEnrollmentAudio:
    mono = ensure_2d_float32(audio).mean(axis=1)
    mono_16k = resample_mono(mono, source_samplerate=samplerate, target_samplerate=ENROLLMENT_AUDIO_SAMPLERATE)
    mono_16k = np.clip(mono_16k, -1.0, 1.0).astype(np.float32, copy=False)
    pcm16 = np.round(mono_16k * 32767.0).astype("<i2", copy=False)
    return VoiceEnrollmentAudio(
        samplerate=ENROLLMENT_AUDIO_SAMPLERATE,
        channels=1,
        sample_count=int(mono_16k.shape[0]),
        encoding="pcm16le/base64",
        data=b64encode(pcm16.tobytes()).decode("ascii"),
    )


def decode_enrollment_audio(profile: VoiceProfile) -> np.ndarray | None:
    enrollment_audio = profile.enrollment_audio
    if enrollment_audio is None:
        return None
    if enrollment_audio.encoding != "pcm16le/base64":
        raise ValueError(f"Unsupported enrollment audio encoding {enrollment_audio.encoding!r}.")
    raw = b64decode(enrollment_audio.data.encode("ascii"))
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if enrollment_audio.channels > 1:
        audio = audio.reshape(-1, enrollment_audio.channels).mean(axis=1)
    return audio[: enrollment_audio.sample_count].reshape(-1, 1)


def profile_has_enrollment_audio(profile: VoiceProfile | None) -> bool:
    return profile is not None and profile.enrollment_audio is not None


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


def resample_mono(
    audio: np.ndarray,
    *,
    source_samplerate: int,
    target_samplerate: int,
) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if source_samplerate <= 0 or target_samplerate <= 0:
        raise ValueError("sample rates must be greater than zero.")
    if source_samplerate == target_samplerate or len(audio) == 0:
        return audio.astype(np.float32, copy=True)

    target_length = max(1, int(round(len(audio) * target_samplerate / source_samplerate)))
    source_positions = np.arange(len(audio), dtype=np.float64)
    target_positions = np.linspace(0.0, max(len(audio) - 1, 0), num=target_length, dtype=np.float64)
    return np.interp(target_positions, source_positions, audio).astype(np.float32)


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
