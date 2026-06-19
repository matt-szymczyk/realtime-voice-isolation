from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from rvi.embedding import EcapaEncoder, cosine_similarity
from rvi.profile import VoiceProfile, ensure_2d_float32, rms
from rvi.segments import CaptureSegment, NOISE, TARGET_SILENT, TARGET_SPEECH, segment_at


TARGET_GATE_CONFIG_FORMAT = "rvi.target-gate-config"
TARGET_GATE_CONFIG_VERSION = 1


class TargetActivityScorerProtocol(Protocol):
    def score(self, audio: np.ndarray, *, samplerate: int) -> "WindowActivityScore":
        """Return a target-speaker activity score for one mono-ish window."""

    def close(self) -> None:
        """Release scorer resources."""


@dataclass(frozen=True, slots=True)
class TargetGateConfig:
    threshold: float = 0.25
    window_ms: float = 1000.0
    hop_ms: float = 250.0
    attack_ms: float = 20.0
    release_ms: float = 350.0
    hangover_ms: float = 300.0
    floor_db: float = -70.0
    energy_floor_db: float = -60.0
    lookahead_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class WindowActivityScore:
    rms_db: float
    energy_score: float
    similarity: float
    target_score: float
    elapsed_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class ActivityFrame:
    start_seconds: float
    end_seconds: float
    rms_db: float
    energy_score: float
    similarity: float
    target_score: float
    active: bool
    label: str | None = None
    score_elapsed_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class ThresholdSuggestion:
    threshold: float
    positive_p20: float | None
    negative_p90: float | None
    separation: float | None
    positive_windows: int
    negative_windows: int


class EcapaTargetActivityScorer:
    def __init__(
        self,
        profile: VoiceProfile | None,
        *,
        config: TargetGateConfig,
        device: str = "cuda:0",
        encoder: Any | None = None,
    ) -> None:
        if profile is None or profile.embedding is None:
            raise ValueError(
                "Target activity scoring requires a profile with an ECAPA embedding. "
                "Create one with `rvi enroll --embedder ecapa --device cuda:0`."
            )
        self._target_vector = np.asarray(profile.embedding.vector, dtype=np.float32)
        self._config = config
        self._encoder = encoder or EcapaEncoder(device=device)

    def score(self, audio: np.ndarray, *, samplerate: int) -> WindowActivityScore:
        started = time.perf_counter()
        mono = ensure_2d_float32(audio).mean(axis=1)
        rms_db = amplitude_to_db(rms(mono))
        if len(mono) == 0 or rms_db <= self._config.energy_floor_db:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return WindowActivityScore(
                rms_db=rms_db,
                energy_score=0.0,
                similarity=0.0,
                target_score=0.0,
                elapsed_ms=elapsed_ms,
            )

        embedding = self._encoder.encode(mono.reshape(-1, 1), samplerate=samplerate)
        similarity = cosine_similarity(self._target_vector, embedding)
        energy_score = energy_to_score(rms_db, floor_db=self._config.energy_floor_db)
        target_score = max(0.0, similarity) * energy_score
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return WindowActivityScore(
            rms_db=rms_db,
            energy_score=energy_score,
            similarity=similarity,
            target_score=target_score,
            elapsed_ms=elapsed_ms,
        )

    def close(self) -> None:
        return None


class TargetActivityGate:
    def __init__(
        self,
        *,
        samplerate: int,
        config: TargetGateConfig,
        scorer: TargetActivityScorerProtocol,
    ) -> None:
        validate_target_gate_config(config)
        if samplerate <= 0:
            raise ValueError("samplerate must be greater than zero.")
        self._samplerate = samplerate
        self._config = config
        self._scorer = scorer
        self._window_frames = max(1, ms_to_frames(config.window_ms, samplerate))
        self._hop_frames = max(1, ms_to_frames(config.hop_ms, samplerate))
        self._input_buffer = np.zeros((0, 1), dtype=np.float32)
        self._output_buffer = np.zeros((0, 1), dtype=np.float32)
        self._envelope = db_to_amplitude(config.floor_db)
        self._hangover_remaining_frames = 0
        self._last_score = 0.0
        self._last_similarity = 0.0
        self._last_rms_db = -120.0
        self._score_calls = 0
        self._score_total_ms = 0.0
        self._score_max_ms = 0.0

    def process(self, block: np.ndarray) -> np.ndarray:
        block = ensure_2d_float32(block)
        mono = block.mean(axis=1, keepdims=True)
        self._input_buffer = np.concatenate([self._input_buffer, mono], axis=0)
        while self._input_buffer.shape[0] >= self._window_frames:
            window = self._input_buffer[: self._window_frames]
            score = self._scorer.score(window, samplerate=self._samplerate)
            self._mark_score(score)
            active = score.target_score >= self._config.threshold
            hop = self._input_buffer[: self._hop_frames].copy()
            self._input_buffer = self._input_buffer[self._hop_frames :]
            self._output_buffer = np.concatenate([self._output_buffer, self._gate_block(hop, active)], axis=0)
        return self._read_output(block.shape[0])

    def process_offline(self, audio: np.ndarray) -> np.ndarray:
        frames = score_target_activity(
            audio,
            samplerate=self._samplerate,
            config=self._config,
            scorer=self._scorer,
        )
        for frame in frames:
            self._score_calls += 1
            self._score_total_ms += frame.score_elapsed_ms
            self._score_max_ms = max(self._score_max_ms, frame.score_elapsed_ms)
            self._last_score = frame.target_score
            self._last_similarity = frame.similarity
            self._last_rms_db = frame.rms_db
        return apply_target_gate(audio, samplerate=self._samplerate, frames=frames, config=self._config)

    def flush(self) -> np.ndarray:
        if self._input_buffer.shape[0] == 0:
            return self._read_output(self._output_buffer.shape[0])
        padding = np.zeros((max(0, self._window_frames - self._input_buffer.shape[0]), 1), dtype=np.float32)
        _ = self.process(np.zeros((0, 1), dtype=np.float32))
        if self._input_buffer.shape[0]:
            window = np.concatenate([self._input_buffer, padding], axis=0)
            score = self._scorer.score(window, samplerate=self._samplerate)
            self._mark_score(score)
            active = score.target_score >= self._config.threshold
            self._output_buffer = np.concatenate(
                [self._output_buffer, self._gate_block(self._input_buffer.copy(), active)],
                axis=0,
            )
            self._input_buffer = np.zeros((0, 1), dtype=np.float32)
        return self._read_output(self._output_buffer.shape[0])

    def stats_snapshot(self) -> dict[str, float | int]:
        score_calls = max(self._score_calls, 1)
        return {
            "backend_target_gate": 1,
            "backend_target_threshold": self._config.threshold,
            "backend_target_score": self._last_score,
            "backend_target_similarity": self._last_similarity,
            "backend_target_rms_db": self._last_rms_db,
            "backend_target_score_calls": self._score_calls,
            "backend_target_score_avg_ms": self._score_total_ms / score_calls,
            "backend_target_score_max_ms": self._score_max_ms,
        }

    def close(self) -> None:
        self._scorer.close()

    def _mark_score(self, score: WindowActivityScore) -> None:
        self._score_calls += 1
        self._score_total_ms += score.elapsed_ms
        self._score_max_ms = max(self._score_max_ms, score.elapsed_ms)
        self._last_score = score.target_score
        self._last_similarity = score.similarity
        self._last_rms_db = score.rms_db

    def _gate_block(self, block: np.ndarray, active: bool) -> np.ndarray:
        if active:
            self._hangover_remaining_frames = ms_to_frames(self._config.hangover_ms, self._samplerate)
            target = 1.0
        elif self._hangover_remaining_frames > 0:
            target = 1.0
        else:
            target = db_to_amplitude(self._config.floor_db)

        gated = smooth_gate_block(
            block,
            samplerate=self._samplerate,
            initial_envelope=self._envelope,
            target=target,
            attack_ms=self._config.attack_ms,
            release_ms=self._config.release_ms,
            floor_db=self._config.floor_db,
        )
        self._envelope = float(gated.final_envelope)
        self._hangover_remaining_frames = max(0, self._hangover_remaining_frames - block.shape[0])
        return gated.audio

    def _read_output(self, frames: int) -> np.ndarray:
        if self._output_buffer.shape[0] < frames:
            missing = frames - self._output_buffer.shape[0]
            self._output_buffer = np.concatenate(
                [self._output_buffer, np.zeros((missing, 1), dtype=np.float32)],
                axis=0,
            )
        output = self._output_buffer[:frames].copy()
        self._output_buffer = self._output_buffer[frames:]
        return output


@dataclass(frozen=True, slots=True)
class SmoothedGateBlock:
    audio: np.ndarray
    final_envelope: float


def score_target_activity(
    audio: np.ndarray,
    *,
    samplerate: int,
    config: TargetGateConfig,
    scorer: TargetActivityScorerProtocol,
    segments: list[CaptureSegment] | None = None,
    threshold: float | None = None,
) -> list[ActivityFrame]:
    validate_target_gate_config(config)
    if samplerate <= 0:
        raise ValueError("samplerate must be greater than zero.")
    mono = ensure_2d_float32(audio).mean(axis=1, keepdims=True)
    total_frames = mono.shape[0]
    if total_frames == 0:
        return []

    window_frames = max(1, ms_to_frames(config.window_ms, samplerate))
    hop_frames = max(1, ms_to_frames(config.hop_ms, samplerate))
    active_threshold = config.threshold if threshold is None else threshold

    frames: list[ActivityFrame] = []
    for start in range(0, total_frames, hop_frames):
        end = min(total_frames, start + window_frames)
        window = mono[start:end]
        if window.shape[0] < window_frames:
            padding = np.zeros((window_frames - window.shape[0], 1), dtype=np.float32)
            window = np.concatenate([window, padding], axis=0)
        score = scorer.score(window, samplerate=samplerate)
        midpoint = (start + end) / (2.0 * samplerate)
        segment = segment_at(segments or [], midpoint) if segments else None
        label = segment.label if segment is not None else None
        frames.append(
            ActivityFrame(
                start_seconds=start / float(samplerate),
                end_seconds=end / float(samplerate),
                rms_db=score.rms_db,
                energy_score=score.energy_score,
                similarity=score.similarity,
                target_score=score.target_score,
                active=score.target_score >= active_threshold,
                label=label,
                score_elapsed_ms=score.elapsed_ms,
            )
        )
        if end >= total_frames:
            break
    return frames


def suggest_threshold(frames: list[ActivityFrame], *, default: float = 0.25) -> ThresholdSuggestion:
    positives = [frame.target_score for frame in frames if frame.label == TARGET_SPEECH]
    negatives = [
        frame.target_score
        for frame in frames
        if frame.label in {NOISE, TARGET_SILENT}
    ]
    if not positives or not negatives:
        threshold = clamp(default, 0.05, 0.95)
        return ThresholdSuggestion(
            threshold=threshold,
            positive_p20=None,
            negative_p90=None,
            separation=None,
            positive_windows=len(positives),
            negative_windows=len(negatives),
        )

    positive_p20 = float(np.percentile(positives, 20))
    negative_p90 = float(np.percentile(negatives, 90))
    if positive_p20 > negative_p90:
        threshold = (positive_p20 + negative_p90) / 2.0
    else:
        threshold = max(default, negative_p90 + 0.05)
    threshold = clamp(threshold, 0.05, 0.95)
    return ThresholdSuggestion(
        threshold=threshold,
        positive_p20=positive_p20,
        negative_p90=negative_p90,
        separation=positive_p20 - negative_p90,
        positive_windows=len(positives),
        negative_windows=len(negatives),
    )


def apply_target_gate(
    audio: np.ndarray,
    *,
    samplerate: int,
    frames: list[ActivityFrame],
    config: TargetGateConfig,
) -> np.ndarray:
    validate_target_gate_config(config)
    mono = ensure_2d_float32(audio).mean(axis=1, keepdims=True)
    total_frames = mono.shape[0]
    if total_frames == 0:
        return mono
    desired = np.zeros(total_frames, dtype=np.float32)
    hangover_frames = ms_to_frames(config.hangover_ms, samplerate)
    lookahead_frames = ms_to_frames(config.lookahead_ms, samplerate)
    for frame in frames:
        if frame.target_score < config.threshold:
            continue
        start = max(0, int(round(frame.start_seconds * samplerate)) - lookahead_frames)
        end = min(total_frames, int(round(frame.end_seconds * samplerate)) + hangover_frames)
        desired[start:end] = 1.0

    floor = db_to_amplitude(config.floor_db)
    attack_coeff = sample_smoothing_coefficient(samplerate, config.attack_ms)
    release_coeff = sample_smoothing_coefficient(samplerate, config.release_ms)
    envelope = floor
    output = np.zeros_like(mono)
    flat = mono[:, 0]
    for index, sample in enumerate(flat):
        target = 1.0 if desired[index] > 0.0 else floor
        coefficient = attack_coeff if target > envelope else release_coeff
        envelope = coefficient * envelope + (1.0 - coefficient) * target
        output[index, 0] = sample * max(floor, envelope)
    return np.clip(output, -1.0, 1.0).astype(np.float32, copy=False)


def smooth_gate_block(
    audio: np.ndarray,
    *,
    samplerate: int,
    initial_envelope: float,
    target: float,
    attack_ms: float,
    release_ms: float,
    floor_db: float,
) -> SmoothedGateBlock:
    mono = ensure_2d_float32(audio).mean(axis=1, keepdims=True)
    floor = db_to_amplitude(floor_db)
    attack_coeff = sample_smoothing_coefficient(samplerate, attack_ms)
    release_coeff = sample_smoothing_coefficient(samplerate, release_ms)
    envelope = max(floor, float(initial_envelope))
    output = np.zeros_like(mono)
    for index, sample in enumerate(mono[:, 0]):
        coefficient = attack_coeff if target > envelope else release_coeff
        envelope = coefficient * envelope + (1.0 - coefficient) * target
        output[index, 0] = sample * max(floor, envelope)
    return SmoothedGateBlock(
        audio=np.clip(output, -1.0, 1.0).astype(np.float32, copy=False),
        final_envelope=envelope,
    )


def frames_with_threshold(frames: list[ActivityFrame], threshold: float) -> list[ActivityFrame]:
    return [replace(frame, active=frame.target_score >= threshold) for frame in frames]


def load_target_gate_config(path: str | Path) -> TargetGateConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") == TARGET_GATE_CONFIG_FORMAT:
        version = int(payload.get("version", 0))
        if version != TARGET_GATE_CONFIG_VERSION:
            raise ValueError(f"Unsupported target gate config version {version}.")
        config_payload = payload.get("config") or {}
    else:
        config_payload = payload
    return TargetGateConfig(**config_payload)


def save_target_gate_config(
    path: str | Path,
    config: TargetGateConfig,
    *,
    summary: dict[str, Any] | None = None,
) -> None:
    payload = {
        "format": TARGET_GATE_CONFIG_FORMAT,
        "version": TARGET_GATE_CONFIG_VERSION,
        "config": asdict(config),
        "summary": summary or {},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_activity_csv(path: str | Path, frames: list[ActivityFrame]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(frames[0]).keys()) if frames else [])
        if not frames:
            handle.write("")
            return
        writer.writeheader()
        for frame in frames:
            writer.writerow(asdict(frame))


def activity_frames_as_dicts(frames: list[ActivityFrame]) -> list[dict[str, Any]]:
    return [asdict(frame) for frame in frames]


def label_summary(frames: list[ActivityFrame]) -> dict[str, dict[str, float | int]]:
    labels = sorted({frame.label for frame in frames if frame.label is not None})
    summary: dict[str, dict[str, float | int]] = {}
    for label in labels:
        scores = [frame.target_score for frame in frames if frame.label == label]
        similarities = [frame.similarity for frame in frames if frame.label == label]
        actives = [frame.active for frame in frames if frame.label == label]
        summary[label or "unknown"] = {
            "windows": len(scores),
            "score_mean": float(np.mean(scores)) if scores else 0.0,
            "score_p20": float(np.percentile(scores, 20)) if scores else 0.0,
            "score_p90": float(np.percentile(scores, 90)) if scores else 0.0,
            "similarity_mean": float(np.mean(similarities)) if similarities else 0.0,
            "active_ratio": float(np.mean(actives)) if actives else 0.0,
        }
    return summary


def validate_target_gate_config(config: TargetGateConfig) -> None:
    if not 0.0 <= config.threshold <= 1.0:
        raise ValueError("target gate threshold must be between 0 and 1.")
    if config.window_ms <= 0:
        raise ValueError("target gate window_ms must be greater than zero.")
    if config.hop_ms <= 0:
        raise ValueError("target gate hop_ms must be greater than zero.")
    if config.attack_ms < 0 or config.release_ms < 0 or config.hangover_ms < 0:
        raise ValueError("target gate smoothing values must be zero or greater.")


def ms_to_frames(value_ms: float, samplerate: int) -> int:
    return max(0, int(round(samplerate * value_ms / 1000.0)))


def amplitude_to_db(value: float) -> float:
    return float(20.0 * np.log10(max(float(value), 1e-12)))


def db_to_amplitude(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def energy_to_score(rms_db: float, *, floor_db: float) -> float:
    return clamp((rms_db - floor_db) / 30.0, 0.0, 1.0)


def sample_smoothing_coefficient(samplerate: int, time_constant_ms: float) -> float:
    if time_constant_ms <= 0:
        return 0.0
    samples = max(1.0, samplerate * time_constant_ms / 1000.0)
    return float(np.exp(-1.0 / samples))


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, float(value)))
