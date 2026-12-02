from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from rvi.activity import (
    EcapaTargetActivityScorer,
    TargetActivityGate,
    TargetActivityScorerProtocol,
    TargetGateConfig,
    load_target_gate_config,
)
from rvi.embedding import EcapaEncoder, cosine_similarity
from rvi.profile import (
    ENROLLMENT_AUDIO_SAMPLERATE,
    VoiceProfile,
    decode_enrollment_audio,
    ensure_2d_float32,
    profile_has_enrollment_audio,
    resample_mono,
    rms,
)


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
    chunk_ms: float = 3000.0
    overlap_ms: float = 500.0
    device: str = "cuda:0"
    gpu_require_embedding: bool = True
    gpu_post_enhance: bool = True
    target_gate_config: str | None = None
    target_threshold: float | None = None
    target_window_ms: float | None = None
    target_hop_ms: float | None = None
    target_attack_ms: float | None = None
    target_release_ms: float | None = None
    target_hangover_ms: float | None = None
    target_floor_db: float | None = None
    target_energy_floor_db: float | None = None
    model_path: str | None = None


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


class GpuCascadeRunner(Protocol):
    def process_chunk(self, chunk: np.ndarray, *, samplerate: int) -> np.ndarray:
        """Return one enhanced mono chunk."""

    def close(self) -> None:
        """Release model resources."""


class GpuCascadeBackend:
    name = "gpu-cascade"

    def __init__(
        self,
        profile: VoiceProfile | None,
        config: BackendConfig,
        *,
        runner: GpuCascadeRunner | None = None,
    ) -> None:
        if not profile_has_enrollment_audio(profile):
            raise ValueError("The gpu-cascade backend requires a v2 profile with enrollment audio.")
        if config.chunk_ms <= 0:
            raise ValueError("chunk-ms must be greater than zero.")
        if config.overlap_ms < 0:
            raise ValueError("overlap-ms must be zero or greater.")

        self._samplerate = config.samplerate
        self._chunk_frames = max(1, int(round(config.samplerate * config.chunk_ms / 1000.0)))
        self._overlap_frames = min(
            self._chunk_frames - 1,
            int(round(config.samplerate * config.overlap_ms / 1000.0)),
        )
        self._hop_frames = max(1, self._chunk_frames - self._overlap_frames)
        self._runner = runner or ClearVoiceSeparationRunner(
            profile,
            device=config.device,
            require_embedding=config.gpu_require_embedding,
            post_enhance=config.gpu_post_enhance,
        )
        self._input_buffer = np.zeros((0, 1), dtype=np.float32)
        self._output_buffer = np.zeros((0, 1), dtype=np.float32)
        self._model_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=2)
        self._output_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=4)
        self._running = threading.Event()
        self._lock = threading.Lock()
        self._stats = {
            "backend_chunks_submitted": 0,
            "backend_chunks_processed": 0,
            "backend_model_queue_drops": 0,
            "backend_output_queue_drops": 0,
            "backend_errors": 0,
            "backend_model_latency_total_ms": 0.0,
            "backend_model_latency_max_ms": 0.0,
        }
        self._running.set()
        self._worker = threading.Thread(target=self._model_worker, name="rvi-gpu-cascade", daemon=True)
        self._worker.start()

    def process(self, block: np.ndarray) -> np.ndarray:
        block = ensure_2d_float32(block)
        mono = block.mean(axis=1, keepdims=True)
        self._input_buffer = np.concatenate([self._input_buffer, mono], axis=0)
        while self._input_buffer.shape[0] >= self._chunk_frames:
            chunk = self._input_buffer[: self._chunk_frames].copy()
            self._input_buffer = self._input_buffer[self._hop_frames :]
            self._submit_chunk(chunk)
        self._pull_ready_output()
        return self._read_output(block.shape[0])

    def process_offline(self, audio: np.ndarray) -> np.ndarray:
        audio = ensure_2d_float32(audio)
        mono = audio.mean(axis=1, keepdims=True)
        outputs: list[np.ndarray] = []
        previous_tail = np.zeros((0, 1), dtype=np.float32)
        for start in range(0, mono.shape[0], self._hop_frames):
            chunk = mono[start : start + self._chunk_frames]
            if chunk.shape[0] < self._chunk_frames:
                padding = np.zeros((self._chunk_frames - chunk.shape[0], 1), dtype=np.float32)
                chunk = np.concatenate([chunk, padding], axis=0)
            started = time.perf_counter()
            processed = ensure_2d_float32(self._runner.process_chunk(chunk, samplerate=self._samplerate))
            model_ms = (time.perf_counter() - started) * 1000.0
            self._mark_processed(model_ms)
            outputs.append(self._emit_hop(processed, previous_tail))
            previous_tail = processed[self._hop_frames : self._hop_frames + self._overlap_frames]
        if not outputs:
            return np.zeros_like(mono)
        return np.concatenate(outputs, axis=0)[: mono.shape[0]].astype(np.float32, copy=False)

    def flush(self) -> np.ndarray:
        return np.zeros((0, 1), dtype=np.float32)

    def stats_snapshot(self) -> dict[str, float | int]:
        with self._lock:
            processed = max(int(self._stats["backend_chunks_processed"]), 1)
            snapshot = dict(self._stats)
        snapshot["backend_model_queue_depth"] = self._model_queue.qsize()
        snapshot["backend_output_queue_depth"] = self._output_queue.qsize()
        snapshot["backend_avg_model_ms"] = snapshot["backend_model_latency_total_ms"] / processed
        runner_snapshot = getattr(self._runner, "stats_snapshot", None)
        if callable(runner_snapshot):
            snapshot.update(runner_snapshot())
        return snapshot

    def close(self) -> None:
        self._running.clear()
        self._worker.join(timeout=2.0)
        self._runner.close()

    def _submit_chunk(self, chunk: np.ndarray) -> None:
        try:
            self._model_queue.put_nowait(chunk)
            with self._lock:
                self._stats["backend_chunks_submitted"] += 1
        except queue.Full:
            try:
                self._model_queue.get_nowait()
            except queue.Empty:
                pass
            with self._lock:
                self._stats["backend_model_queue_drops"] += 1
            try:
                self._model_queue.put_nowait(chunk)
                with self._lock:
                    self._stats["backend_chunks_submitted"] += 1
            except queue.Full:
                with self._lock:
                    self._stats["backend_model_queue_drops"] += 1

    def _model_worker(self) -> None:
        previous_tail = np.zeros((0, 1), dtype=np.float32)
        while self._running.is_set() or not self._model_queue.empty():
            try:
                chunk = self._model_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                started = time.perf_counter()
                processed = ensure_2d_float32(self._runner.process_chunk(chunk, samplerate=self._samplerate))
                model_ms = (time.perf_counter() - started) * 1000.0
                hop = self._emit_hop(processed, previous_tail)
                previous_tail = processed[self._hop_frames : self._hop_frames + self._overlap_frames]
                self._queue_output(hop)
                self._mark_processed(model_ms)
            except Exception as exc:
                with self._lock:
                    self._stats["backend_errors"] += 1
                    self._stats["backend_last_error"] = str(exc)

    def _emit_hop(self, processed: np.ndarray, previous_tail: np.ndarray) -> np.ndarray:
        processed = ensure_2d_float32(processed)
        if processed.shape[0] < self._hop_frames:
            padding = np.zeros((self._hop_frames - processed.shape[0], processed.shape[1]), dtype=np.float32)
            processed = np.concatenate([processed, padding], axis=0)
        hop = processed[: self._hop_frames].copy()
        fade_frames = min(previous_tail.shape[0], hop.shape[0], self._overlap_frames)
        if fade_frames > 0:
            ramp = np.linspace(0.0, 1.0, fade_frames, endpoint=False, dtype=np.float32).reshape(-1, 1)
            hop[:fade_frames] = previous_tail[:fade_frames] * (1.0 - ramp) + hop[:fade_frames] * ramp
        return hop.astype(np.float32, copy=False)

    def _queue_output(self, block: np.ndarray) -> None:
        try:
            self._output_queue.put_nowait(block)
        except queue.Full:
            try:
                self._output_queue.get_nowait()
            except queue.Empty:
                pass
            with self._lock:
                self._stats["backend_output_queue_drops"] += 1
            try:
                self._output_queue.put_nowait(block)
            except queue.Full:
                with self._lock:
                    self._stats["backend_output_queue_drops"] += 1

    def _pull_ready_output(self) -> None:
        blocks: list[np.ndarray] = []
        while True:
            try:
                blocks.append(self._output_queue.get_nowait())
            except queue.Empty:
                break
        if blocks:
            self._output_buffer = np.concatenate([self._output_buffer, *blocks], axis=0)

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

    def _mark_processed(self, model_ms: float) -> None:
        with self._lock:
            self._stats["backend_chunks_processed"] += 1
            self._stats["backend_model_latency_total_ms"] += model_ms
            self._stats["backend_model_latency_max_ms"] = max(
                self._stats["backend_model_latency_max_ms"],
                model_ms,
            )


class GpuCascadeGateBackend:
    name = "gpu-cascade-gate"

    def __init__(
        self,
        profile: VoiceProfile | None,
        config: BackendConfig,
        *,
        runner: GpuCascadeRunner | None = None,
    ) -> None:
        self._blocksize = config.blocksize
        self._cascade = GpuCascadeBackend(profile, config, runner=runner)
        self._gate = GainGateBackend(config)

    def process(self, block: np.ndarray) -> np.ndarray:
        return self._gate.process(self._cascade.process(block))

    def process_offline(self, audio: np.ndarray) -> np.ndarray:
        processed = self._cascade.process_offline(audio)
        return self._process_gate_blocks(processed)

    def flush(self) -> np.ndarray:
        flushed = self._cascade.flush()
        if flushed.shape[0] == 0:
            return flushed
        return self._process_gate_blocks(flushed)

    def stats_snapshot(self) -> dict[str, float | int]:
        snapshot = self._cascade.stats_snapshot()
        snapshot["backend_hybrid_gate"] = 1
        return snapshot

    def close(self) -> None:
        self._cascade.close()
        self._gate.close()

    def _process_gate_blocks(self, audio: np.ndarray) -> np.ndarray:
        audio = ensure_2d_float32(audio)
        outputs: list[np.ndarray] = []
        for start in range(0, audio.shape[0], self._blocksize):
            outputs.append(self._gate.process(audio[start : start + self._blocksize]))
        if not outputs:
            return np.zeros_like(audio)
        return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)


class GpuCascadeTargetGateBackend:
    name = "gpu-cascade-target-gate"

    def __init__(
        self,
        profile: VoiceProfile | None,
        config: BackendConfig,
        *,
        runner: GpuCascadeRunner | None = None,
        activity_scorer: TargetActivityScorerProtocol | None = None,
    ) -> None:
        self._cascade = GpuCascadeBackend(profile, config, runner=runner)
        self._target_config = target_gate_config_from_backend_config(config)
        scorer = activity_scorer or EcapaTargetActivityScorer(
            profile,
            config=self._target_config,
            device=config.device,
        )
        self._target_gate = TargetActivityGate(
            samplerate=config.samplerate,
            config=self._target_config,
            scorer=scorer,
        )

    def process(self, block: np.ndarray) -> np.ndarray:
        return self._target_gate.process(self._cascade.process(block))

    def process_offline(self, audio: np.ndarray) -> np.ndarray:
        processed = self._cascade.process_offline(audio)
        return self._target_gate.process_offline(processed)

    def flush(self) -> np.ndarray:
        flushed = self._cascade.flush()
        if flushed.shape[0] > 0:
            _ = self._target_gate.process(flushed)
        return self._target_gate.flush()

    def stats_snapshot(self) -> dict[str, float | int]:
        snapshot = self._cascade.stats_snapshot()
        snapshot.update(self._target_gate.stats_snapshot())
        return snapshot

    def close(self) -> None:
        self._cascade.close()
        self._target_gate.close()


class ClearVoiceSeparationRunner:
    def __init__(
        self,
        profile: VoiceProfile | None,
        *,
        device: str,
        require_embedding: bool = True,
        post_enhance: bool = True,
    ) -> None:
        if profile is None:
            raise ValueError("A voice profile is required for ClearVoice separation.")
        enrollment_audio = decode_enrollment_audio(profile)
        if enrollment_audio is None:
            raise ValueError("A v2 profile with enrollment audio is required.")
        if require_embedding and profile.embedding is None:
            raise ValueError(
                "gpu-cascade requires a speaker embedding. "
                "Re-enroll with `rvi enroll --output profile.rvi --embedder ecapa --device cuda`."
            )

        try:
            from clearvoice import ClearVoice
        except ImportError as exc:
            raise RuntimeError("gpu-cascade requires ClearVoice. Install `python -m pip install -e .[gpu]`.") from exc

        self._separator = ClearVoice(task="speech_separation", model_names=["MossFormer2_SS_16K"])
        self._enhancer = (
            ClearVoice(task="speech_enhancement", model_names=["MossFormer2_SE_48K"]) if post_enhance else None
        )
        self._target_vector = np.asarray(profile.embedding.vector, dtype=np.float32) if profile.embedding else None
        self._encoder = EcapaEncoder(device=device) if self._target_vector is not None else None
        self._last_selection_score: float | None = None
        self._last_candidate_count = 0

    def process_chunk(self, chunk: np.ndarray, *, samplerate: int) -> np.ndarray:
        mono = ensure_2d_float32(chunk).mean(axis=1)
        audio_16k = resample_mono(
            mono,
            source_samplerate=samplerate,
            target_samplerate=ENROLLMENT_AUDIO_SAMPLERATE,
        )
        separated = self._separator(audio_16k.reshape(1, -1).astype(np.float32), False)
        candidates = _separated_candidates(separated)
        selected = self._select_candidate(candidates)
        if self._enhancer is not None and selected.size:
            selected = self._enhance_selected(selected)
        output = resample_mono(
            selected,
            source_samplerate=48_000 if self._enhancer is not None else ENROLLMENT_AUDIO_SAMPLERATE,
            target_samplerate=samplerate,
        )
        return output.reshape(-1, 1)

    def close(self) -> None:
        return None

    def stats_snapshot(self) -> dict[str, float | int]:
        return {
            "backend_candidate_count": self._last_candidate_count,
            "backend_last_selection_score": self._last_selection_score or 0.0,
        }

    def _select_candidate(self, candidates: list[np.ndarray]) -> np.ndarray:
        self._last_candidate_count = len(candidates)
        if not candidates:
            self._last_selection_score = None
            return np.zeros(0, dtype=np.float32)
        if self._target_vector is None or self._encoder is None:
            self._last_selection_score = None
            return max(candidates, key=rms)
        scored = [
            (
                cosine_similarity(
                    self._target_vector,
                    self._encoder.encode(candidate, samplerate=ENROLLMENT_AUDIO_SAMPLERATE),
                ),
                candidate,
            )
            for candidate in candidates
        ]
        score, candidate = max(scored, key=lambda item: item[0])
        self._last_selection_score = score
        return candidate

    def _enhance_selected(self, selected_16k: np.ndarray) -> np.ndarray:
        selected_48k = resample_mono(
            selected_16k,
            source_samplerate=ENROLLMENT_AUDIO_SAMPLERATE,
            target_samplerate=48_000,
        )
        enhanced = self._enhancer(selected_48k.reshape(1, -1).astype(np.float32), False)
        return _batch_output(enhanced)


def _separated_candidates(output: np.ndarray) -> list[np.ndarray]:
    output = np.asarray(output, dtype=np.float32)
    if output.ndim == 3:
        return [output[index, 0, :].astype(np.float32, copy=False) for index in range(output.shape[0])]
    if output.ndim == 2:
        return [output[index, :].astype(np.float32, copy=False) for index in range(output.shape[0])]
    if output.ndim == 1:
        return [output.astype(np.float32, copy=False)]
    raise ValueError(f"ClearVoice returned unsupported shape {output.shape}.")


def _batch_output(output: np.ndarray) -> np.ndarray:
    output = np.asarray(output, dtype=np.float32)
    if output.ndim == 2:
        return output[0, :].astype(np.float32, copy=False)
    if output.ndim == 1:
        return output.astype(np.float32, copy=False)
    raise ValueError(f"ClearVoice enhancement returned unsupported shape {output.shape}.")


def available_backend_names() -> tuple[str, ...]:
    return (
        "passthrough",
        "gain-gate",
        "target-speaker",
        "gpu-cascade",
        "gpu-cascade-gate",
        "gpu-cascade-target-gate",
        "stream-tse",
    )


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
    if normalized == "gpu-cascade":
        return GpuCascadeBackend(profile, config)
    if normalized in {"gpu-cascade-gate", "gpu-hybrid", "gpu-hybrid-gate"}:
        return GpuCascadeGateBackend(profile, config)
    if normalized in {"gpu-cascade-target-gate", "gpu-target-gate", "target-gate"}:
        return GpuCascadeTargetGateBackend(profile, config)
    if normalized == "stream-tse":
        from rvi.stream_backend import StreamTseBackend

        return StreamTseBackend(profile, config)

    choices = ", ".join(available_backend_names())
    raise ValueError(f"Unknown backend {name!r}. Available backends: {choices}.")


def target_gate_config_from_backend_config(config: BackendConfig) -> TargetGateConfig:
    target_config = (
        load_target_gate_config(config.target_gate_config)
        if config.target_gate_config is not None
        else TargetGateConfig()
    )
    return replace(
        target_config,
        threshold=config.target_threshold if config.target_threshold is not None else target_config.threshold,
        window_ms=config.target_window_ms if config.target_window_ms is not None else target_config.window_ms,
        hop_ms=config.target_hop_ms if config.target_hop_ms is not None else target_config.hop_ms,
        attack_ms=config.target_attack_ms if config.target_attack_ms is not None else target_config.attack_ms,
        release_ms=config.target_release_ms if config.target_release_ms is not None else target_config.release_ms,
        hangover_ms=config.target_hangover_ms if config.target_hangover_ms is not None else target_config.hangover_ms,
        floor_db=config.target_floor_db if config.target_floor_db is not None else target_config.floor_db,
        energy_floor_db=(
            config.target_energy_floor_db
            if config.target_energy_floor_db is not None
            else target_config.energy_floor_db
        ),
    )


def db_to_amplitude(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def smoothing_coefficient(block_ms: float, time_constant_ms: float) -> float:
    if time_constant_ms <= 0:
        return 0.0
    return float(np.exp(-block_ms / time_constant_ms))
