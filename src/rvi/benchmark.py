from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rvi.audio import coerce_output_block
from rvi.profile import VoiceProfile, ensure_2d_float32, rms
from rvi.segments import CaptureSegment, TARGET_SILENT, TARGET_SPEECH, segment_frame_bounds


@dataclass(frozen=True, slots=True)
class OfflineProcessResult:
    audio: np.ndarray
    elapsed_seconds: float
    backend_stats: dict[str, Any]


@dataclass(frozen=True, slots=True)
class BenchmarkMetrics:
    backend: str
    input_seconds: float
    process_seconds: float
    real_time_factor: float
    input_rms: float
    output_rms: float
    input_peak: float
    output_peak: float
    output_clipped_samples: int
    noise_seconds: float
    input_noise_rms: float
    output_noise_rms: float
    noise_attenuation_db: float
    speech_segment_rms_ratio_db: float
    ecapa_similarity_before: float | None = None
    ecapa_similarity_after: float | None = None
    segment_metrics: dict[str, float | int] | None = None
    error: str | None = None


def process_audio_offline(
    audio: np.ndarray,
    backend: Any,
    *,
    blocksize: int,
    output_channels: int | None = None,
) -> OfflineProcessResult:
    if blocksize <= 0:
        raise ValueError("blocksize must be greater than zero.")

    audio = ensure_2d_float32(audio)
    process_offline = getattr(backend, "process_offline", None)
    started = time.perf_counter()
    if callable(process_offline):
        processed = ensure_2d_float32(process_offline(audio))
    else:
        processed = _process_blocks(audio, backend, blocksize=blocksize, output_channels=output_channels)
    elapsed = time.perf_counter() - started

    processed = fit_audio_length(processed, audio.shape[0])
    stats_snapshot = getattr(backend, "stats_snapshot", None)
    backend_stats = stats_snapshot() if callable(stats_snapshot) else {}
    return OfflineProcessResult(audio=processed, elapsed_seconds=elapsed, backend_stats=dict(backend_stats))


def compute_benchmark_metrics(
    *,
    backend_name: str,
    input_audio: np.ndarray,
    output_audio: np.ndarray,
    samplerate: int,
    process_seconds: float,
    noise_seconds: float,
    profile: VoiceProfile | None = None,
    segments: list[CaptureSegment] | None = None,
    ecapa_similarity_before: float | None = None,
    ecapa_similarity_after: float | None = None,
    error: str | None = None,
) -> BenchmarkMetrics:
    del profile
    if samplerate <= 0:
        raise ValueError("samplerate must be greater than zero.")

    input_mono = ensure_2d_float32(input_audio).mean(axis=1)
    output_mono = ensure_2d_float32(output_audio).mean(axis=1)
    frames = min(len(input_mono), len(output_mono))
    input_mono = input_mono[:frames]
    output_mono = output_mono[:frames]
    input_seconds = frames / float(samplerate)
    real_time_factor = process_seconds / max(input_seconds, 1e-9)

    noise_frames = min(frames, max(0, int(round(noise_seconds * samplerate))))
    input_noise = input_mono[:noise_frames]
    output_noise = output_mono[:noise_frames]
    speech_input = input_mono[noise_frames:] if noise_frames < frames else input_mono
    speech_output = output_mono[noise_frames:] if noise_frames < frames else output_mono

    input_noise_rms = rms(input_noise)
    output_noise_rms = rms(output_noise)
    speech_segment_rms_ratio_db = amplitude_to_db(rms(speech_output)) - amplitude_to_db(rms(speech_input))
    noise_attenuation_db = amplitude_to_db(input_noise_rms) - amplitude_to_db(output_noise_rms)

    return BenchmarkMetrics(
        backend=backend_name,
        input_seconds=input_seconds,
        process_seconds=process_seconds,
        real_time_factor=real_time_factor,
        input_rms=rms(input_mono),
        output_rms=rms(output_mono),
        input_peak=float(np.max(np.abs(input_mono))) if frames else 0.0,
        output_peak=float(np.max(np.abs(output_mono))) if frames else 0.0,
        output_clipped_samples=int(np.count_nonzero(np.abs(output_mono) >= 0.999)),
        noise_seconds=noise_frames / float(samplerate),
        input_noise_rms=input_noise_rms,
        output_noise_rms=output_noise_rms,
        noise_attenuation_db=noise_attenuation_db,
        speech_segment_rms_ratio_db=speech_segment_rms_ratio_db,
        ecapa_similarity_before=ecapa_similarity_before,
        ecapa_similarity_after=ecapa_similarity_after,
        segment_metrics=(
            compute_segment_metrics(
                input_mono,
                output_mono,
                samplerate=samplerate,
                segments=segments,
            )
            if segments
            else None
        ),
        error=error,
    )


def metrics_as_dict(metrics: BenchmarkMetrics) -> dict[str, Any]:
    return asdict(metrics)


def write_report(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def compute_segment_metrics(
    input_mono: np.ndarray,
    output_mono: np.ndarray,
    *,
    samplerate: int,
    segments: list[CaptureSegment],
    onset_seconds: float = 0.5,
    hangover_seconds: float = 0.5,
) -> dict[str, float | int]:
    frames = min(len(input_mono), len(output_mono))
    input_mono = np.asarray(input_mono[:frames], dtype=np.float32)
    output_mono = np.asarray(output_mono[:frames], dtype=np.float32)

    target_speech_input = _labeled_audio(input_mono, segments, samplerate, frames, {TARGET_SPEECH})
    target_speech_output = _labeled_audio(output_mono, segments, samplerate, frames, {TARGET_SPEECH})
    target_silent_input = _labeled_audio(input_mono, segments, samplerate, frames, {TARGET_SILENT})
    target_silent_output = _labeled_audio(output_mono, segments, samplerate, frames, {TARGET_SILENT})
    onset_input = _edge_audio(
        input_mono,
        segments,
        samplerate,
        frames,
        labels={TARGET_SPEECH},
        edge_seconds=onset_seconds,
        from_start=True,
    )
    onset_output = _edge_audio(
        output_mono,
        segments,
        samplerate,
        frames,
        labels={TARGET_SPEECH},
        edge_seconds=onset_seconds,
        from_start=True,
    )
    hangover_input = _edge_audio(
        input_mono,
        segments,
        samplerate,
        frames,
        labels={TARGET_SILENT},
        edge_seconds=hangover_seconds,
        from_start=True,
    )
    hangover_output = _edge_audio(
        output_mono,
        segments,
        samplerate,
        frames,
        labels={TARGET_SILENT},
        edge_seconds=hangover_seconds,
        from_start=True,
    )

    return {
        "target_speech_seconds": len(target_speech_input) / float(samplerate),
        "target_silent_seconds": len(target_silent_input) / float(samplerate),
        "target_silent_attenuation_db": amplitude_to_db(rms(target_silent_input))
        - amplitude_to_db(rms(target_silent_output)),
        "target_speech_rms_delta_db": amplitude_to_db(rms(target_speech_output))
        - amplitude_to_db(rms(target_speech_input)),
        "phrase_onset_rms_delta_db": amplitude_to_db(rms(onset_output)) - amplitude_to_db(rms(onset_input)),
        "hangover_bleed_attenuation_db": amplitude_to_db(rms(hangover_input)) - amplitude_to_db(rms(hangover_output)),
    }


def amplitude_to_db(value: float) -> float:
    return float(20.0 * np.log10(max(float(value), 1e-12)))


def _labeled_audio(
    audio: np.ndarray,
    segments: list[CaptureSegment],
    samplerate: int,
    total_frames: int,
    labels: set[str],
) -> np.ndarray:
    chunks = []
    for segment in segments:
        if segment.label not in labels:
            continue
        start, end = segment_frame_bounds(segment, samplerate=samplerate, total_frames=total_frames)
        if end > start:
            chunks.append(audio[start:end])
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


def _edge_audio(
    audio: np.ndarray,
    segments: list[CaptureSegment],
    samplerate: int,
    total_frames: int,
    *,
    labels: set[str],
    edge_seconds: float,
    from_start: bool,
) -> np.ndarray:
    chunks = []
    edge_frames = max(1, int(round(edge_seconds * samplerate)))
    for segment in segments:
        if segment.label not in labels:
            continue
        start, end = segment_frame_bounds(segment, samplerate=samplerate, total_frames=total_frames)
        if end <= start:
            continue
        if from_start:
            edge_start, edge_end = start, min(end, start + edge_frames)
        else:
            edge_start, edge_end = max(start, end - edge_frames), end
        chunks.append(audio[edge_start:edge_end])
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


def fit_audio_length(audio: np.ndarray, frames: int) -> np.ndarray:
    audio = ensure_2d_float32(audio)
    if audio.shape[0] >= frames:
        return audio[:frames].astype(np.float32, copy=False)
    padding = np.zeros((frames - audio.shape[0], audio.shape[1]), dtype=np.float32)
    return np.concatenate([audio, padding], axis=0)


def _process_blocks(
    audio: np.ndarray,
    backend: Any,
    *,
    blocksize: int,
    output_channels: int | None,
) -> np.ndarray:
    channels = output_channels or audio.shape[1]
    outputs: list[np.ndarray] = []
    for start in range(0, audio.shape[0], blocksize):
        block = audio[start : start + blocksize]
        processed = coerce_output_block(backend.process(block), channels)
        outputs.append(fit_audio_length(processed, block.shape[0]))

    flush = getattr(backend, "flush", None)
    if callable(flush):
        flushed = ensure_2d_float32(flush())
        if flushed.shape[0]:
            outputs.append(coerce_output_block(flushed, channels))

    if not outputs:
        return np.zeros((0, channels), dtype=np.float32)
    return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)
