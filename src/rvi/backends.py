from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from rvi.profile import VoiceProfile


class AudioBackend(Protocol):
    """Audio processor that runs outside the PortAudio callback."""

    name: str

    def process(self, block: np.ndarray) -> np.ndarray:
        """Return a processed float32 audio block."""

    def close(self) -> None:
        """Release backend resources."""


@dataclass(slots=True)
class BackendConfig:
    gain_db: float = 0.0
    gate_threshold_db: float = -50.0
    gate_floor_db: float = -80.0
    gate_attack_ms: float = 8.0
    gate_release_ms: float = 80.0
    samplerate: int = 44_100
    blocksize: int = 480


class PassthroughBackend:
    name = "passthrough"

    def process(self, block: np.ndarray) -> np.ndarray:
        return block

    def close(self) -> None:
        return None


class GainGateBackend:
    name = "gain-gate"

    def __init__(self, config: BackendConfig) -> None:
        self._gain = db_to_amplitude(config.gain_db)
        self._threshold = db_to_amplitude(config.gate_threshold_db)
        self._floor = db_to_amplitude(config.gate_floor_db)
        block_ms = 1000.0 * config.blocksize / config.samplerate
        self._attack = smoothing_coefficient(block_ms, config.gate_attack_ms)
        self._release = smoothing_coefficient(block_ms, config.gate_release_ms)
        self._envelope = 1.0

    def process(self, block: np.ndarray) -> np.ndarray:
        rms = float(np.sqrt(np.mean(np.square(block), dtype=np.float64)))
        target = 1.0 if rms >= self._threshold else self._floor
        coefficient = self._attack if target > self._envelope else self._release
        self._envelope = coefficient * self._envelope + (1.0 - coefficient) * target

        processed = block * self._gain * self._envelope
        return np.clip(processed, -1.0, 1.0).astype(np.float32, copy=False)

    def close(self) -> None:
        return None


class TargetSpeakerPlaceholderBackend:
    name = "target-speaker"

    def __init__(self, profile: VoiceProfile | None, config: BackendConfig) -> None:
        self._profile = profile
        self._gate = GainGateBackend(config)
        self._target_rms = max(profile.features.rms, 0.02) if profile is not None else 0.05

    def process(self, block: np.ndarray) -> np.ndarray:
        gated = self._gate.process(block)
        rms = float(np.sqrt(np.mean(np.square(gated), dtype=np.float64)))
        if rms <= 1e-8:
            return gated

        # Placeholder behavior: keep levels close to the enrolled sample.
        # Future model backends can replace this class without touching the stream.
        correction = np.clip(self._target_rms / rms, 0.5, 2.0)
        return np.clip(gated * correction, -1.0, 1.0).astype(np.float32, copy=False)

    def close(self) -> None:
        self._gate.close()


def available_backend_names() -> tuple[str, ...]:
    return ("passthrough", "gain-gate", "target-speaker")


def create_backend(
    name: str,
    *,
    config: BackendConfig,
    profile: VoiceProfile | None = None,
) -> AudioBackend:
    normalized = name.strip().lower()
    if normalized == "passthrough":
        return PassthroughBackend()
    if normalized == "gain-gate":
        return GainGateBackend(config)
    if normalized in {"target-speaker", "target-speaker-experimental"}:
        return TargetSpeakerPlaceholderBackend(profile, config)

    choices = ", ".join(available_backend_names())
    raise ValueError(f"Unknown backend {name!r}. Available backends: {choices}.")


def db_to_amplitude(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def smoothing_coefficient(block_ms: float, time_constant_ms: float) -> float:
    if time_constant_ms <= 0:
        return 0.0
    return float(np.exp(-block_ms / time_constant_ms))
