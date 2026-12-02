from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rvi.backends import AudioBackend


@dataclass(slots=True)
class AudioBlock:
    data: np.ndarray
    captured_at: float


@dataclass(slots=True)
class OutputBlock:
    data: np.ndarray
    captured_at: float
    process_ms: float
    input_queue_ms: float
    ready_at: float


@dataclass(slots=True)
class PipelineStats:
    start_time: float = field(default_factory=time.perf_counter)
    callbacks: int = 0
    input_blocks: int = 0
    output_blocks: int = 0
    frames_in: int = 0
    frames_out: int = 0
    input_queue_drops: int = 0
    output_queue_drops: int = 0
    input_frames_dropped: int = 0
    output_frames_dropped: int = 0
    output_starvations: int = 0
    portaudio_input_overflows: int = 0
    portaudio_output_underflows: int = 0
    callback_statuses: int = 0
    worker_errors: int = 0
    process_latency_total_ms: float = 0.0
    process_latency_max_ms: float = 0.0
    process_latency_samples_ms: list[float] = field(default_factory=list)
    end_to_end_latency_total_ms: float = 0.0
    end_to_end_latency_max_ms: float = 0.0
    input_queue_latency_total_ms: float = 0.0
    input_queue_latency_max_ms: float = 0.0
    output_queue_latency_total_ms: float = 0.0
    output_queue_latency_max_ms: float = 0.0
    portaudio_input_latency_ms: float = 0.0
    portaudio_output_latency_ms: float = 0.0
    latency_samples: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def mark_callback(self, status: Any) -> None:
        with self._lock:
            self.callbacks += 1
            if status:
                self.callback_statuses += 1
            if getattr(status, "input_overflow", False):
                self.portaudio_input_overflows += 1
            if getattr(status, "output_underflow", False):
                self.portaudio_output_underflows += 1

    def mark_input(self, frames: int) -> None:
        with self._lock:
            self.input_blocks += 1
            self.frames_in += frames

    def mark_output(
        self,
        frames: int,
        captured_at: float,
        process_ms: float,
        input_queue_ms: float,
        ready_at: float,
    ) -> None:
        now = time.perf_counter()
        end_to_end_ms = (now - captured_at) * 1000.0
        output_queue_ms = (now - ready_at) * 1000.0
        with self._lock:
            self.output_blocks += 1
            self.frames_out += frames
            self.latency_samples += 1
            self.process_latency_total_ms += process_ms
            self.process_latency_max_ms = max(self.process_latency_max_ms, process_ms)
            if len(self.process_latency_samples_ms) >= 4096:
                del self.process_latency_samples_ms[:2048]
            self.process_latency_samples_ms.append(process_ms)
            self.end_to_end_latency_total_ms += end_to_end_ms
            self.end_to_end_latency_max_ms = max(self.end_to_end_latency_max_ms, end_to_end_ms)
            self.input_queue_latency_total_ms += input_queue_ms
            self.input_queue_latency_max_ms = max(self.input_queue_latency_max_ms, input_queue_ms)
            self.output_queue_latency_total_ms += output_queue_ms
            self.output_queue_latency_max_ms = max(self.output_queue_latency_max_ms, output_queue_ms)

    def set_portaudio_latency(self, latency: Any) -> None:
        if isinstance(latency, (tuple, list)) and len(latency) == 2:
            input_latency, output_latency = latency
        else:
            input_latency = output_latency = latency or 0.0
        with self._lock:
            self.portaudio_input_latency_ms = float(input_latency) * 1000.0
            self.portaudio_output_latency_ms = float(output_latency) * 1000.0

    def mark_input_drop(self, frames: int) -> None:
        with self._lock:
            self.input_queue_drops += 1
            self.input_frames_dropped += frames

    def mark_output_drop(self, frames: int) -> None:
        with self._lock:
            self.output_queue_drops += 1
            self.output_frames_dropped += frames

    def mark_starvation(self) -> None:
        with self._lock:
            self.output_starvations += 1

    def mark_worker_error(self) -> None:
        with self._lock:
            self.worker_errors += 1

    def snapshot(self) -> dict[str, float | int]:
        with self._lock:
            elapsed = max(time.perf_counter() - self.start_time, 1e-9)
            latency_samples = max(self.latency_samples, 1)
            underruns = self.output_starvations + self.portaudio_output_underflows
            overruns = self.input_queue_drops + self.portaudio_input_overflows
            dropped_frames = self.input_frames_dropped + self.output_frames_dropped
            process_values = np.asarray(self.process_latency_samples_ms, dtype=np.float64)
            return {
                "elapsed_seconds": elapsed,
                "callbacks": self.callbacks,
                "input_blocks": self.input_blocks,
                "output_blocks": self.output_blocks,
                "frames_in": self.frames_in,
                "frames_out": self.frames_out,
                "underruns": underruns,
                "overruns": overruns,
                "input_queue_drops": self.input_queue_drops,
                "output_queue_drops": self.output_queue_drops,
                "input_frames_dropped": self.input_frames_dropped,
                "output_frames_dropped": self.output_frames_dropped,
                "dropped_frames": dropped_frames,
                "output_starvations": self.output_starvations,
                "portaudio_input_overflows": self.portaudio_input_overflows,
                "portaudio_output_underflows": self.portaudio_output_underflows,
                "callback_statuses": self.callback_statuses,
                "worker_errors": self.worker_errors,
                "average_process_ms": self.process_latency_total_ms / latency_samples,
                "max_process_ms": self.process_latency_max_ms,
                "process_p50_ms": float(np.percentile(process_values, 50)) if process_values.size else 0.0,
                "process_p95_ms": float(np.percentile(process_values, 95)) if process_values.size else 0.0,
                "average_end_to_end_ms": self.end_to_end_latency_total_ms / latency_samples,
                "max_end_to_end_ms": self.end_to_end_latency_max_ms,
                "average_input_queue_ms": self.input_queue_latency_total_ms / latency_samples,
                "max_input_queue_ms": self.input_queue_latency_max_ms,
                "average_output_queue_ms": self.output_queue_latency_total_ms / latency_samples,
                "max_output_queue_ms": self.output_queue_latency_max_ms,
                "portaudio_input_latency_ms": self.portaudio_input_latency_ms,
                "portaudio_output_latency_ms": self.portaudio_output_latency_ms,
                "input_blocks_per_second": self.input_blocks / elapsed,
                "output_blocks_per_second": self.output_blocks / elapsed,
            }


class RealTimePipeline:
    def __init__(
        self,
        *,
        backend: AudioBackend,
        input_device: int | None,
        output_device: int | None,
        samplerate: int,
        blocksize: int,
        input_channels: int,
        output_channels: int,
        latency: str | float | None = "low",
        queue_ms: float = 250.0,
    ) -> None:
        self.backend = backend
        self.input_device = input_device
        self.output_device = output_device
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.latency = latency
        if samplerate <= 0:
            raise ValueError("samplerate must be greater than zero.")
        if blocksize <= 0:
            raise ValueError("blocksize must be greater than zero.")
        if input_channels <= 0 or output_channels <= 0:
            raise ValueError("input and output channel counts must be greater than zero.")
        if queue_ms <= 0:
            raise ValueError("queue-ms must be greater than zero.")
        max_blocks = max(2, int(round(queue_ms / (1000.0 * blocksize / samplerate))))
        self._input_queue: queue.Queue[AudioBlock] = queue.Queue(maxsize=max_blocks)
        self._output_queue: queue.Queue[OutputBlock] = queue.Queue(maxsize=max_blocks)
        self._running = threading.Event()
        self._worker: threading.Thread | None = None
        self._stream: Any | None = None
        self.stats = PipelineStats()

    def start(self) -> None:
        if self._running.is_set():
            return

        sd = import_sounddevice()
        try:
            self._running.set()
            self._worker = threading.Thread(target=self._worker_loop, name="rvi-audio-worker", daemon=True)
            self._worker.start()
            self._stream = sd.Stream(
                device=(self.input_device, self.output_device),
                samplerate=self.samplerate,
                blocksize=self.blocksize,
                channels=(self.input_channels, self.output_channels),
                dtype="float32",
                latency=self.latency,
                callback=self._callback,
            )
            self._stream.start()
            self.stats.set_portaudio_latency(getattr(self._stream, "latency", 0.0))
        except Exception:
            self._running.clear()
            if self._stream is not None:
                self._stream.close()
                self._stream = None
            if self._worker is not None:
                self._worker.join(timeout=2.0)
                self._worker = None
            self.backend.close()
            raise

    def stop(self) -> None:
        self._running.clear()
        stream = self._stream
        self._stream = None
        if stream is not None:
            stream.stop()
            stream.close()
        if self._worker is not None:
            self._worker.join(timeout=2.0)
            self._worker = None
        self.backend.close()

    def _callback(self, indata: np.ndarray, outdata: np.ndarray, frames: int, _time: Any, status: Any) -> None:
        self.stats.mark_callback(status)

        block = AudioBlock(indata.copy(), time.perf_counter() - frames / float(self.samplerate))
        try:
            self._input_queue.put_nowait(block)
            self.stats.mark_input(frames)
        except queue.Full:
            dropped = self._drop_oldest(self._input_queue)
            if dropped is not None:
                self.stats.mark_input_drop(dropped.data.shape[0])
            try:
                self._input_queue.put_nowait(block)
                self.stats.mark_input(frames)
            except queue.Full:
                self.stats.mark_input_drop(frames)

        try:
            processed = self._output_queue.get_nowait()
        except queue.Empty:
            outdata.fill(0.0)
            self.stats.mark_starvation()
            return

        if processed.data.shape == outdata.shape:
            outdata[:] = processed.data
            self.stats.mark_output(
                frames,
                processed.captured_at,
                processed.process_ms,
                processed.input_queue_ms,
                processed.ready_at,
            )
        else:
            outdata.fill(0.0)
            self.stats.mark_starvation()

    def _worker_loop(self) -> None:
        while self._running.is_set():
            try:
                block = self._input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                input_queue_ms = (time.perf_counter() - block.captured_at) * 1000.0
                started = time.perf_counter()
                processed = self.backend.process(block.data)
                process_ms = (time.perf_counter() - started) * 1000.0
                processed = coerce_output_block(processed, self.output_channels)
                self._put_output(
                    OutputBlock(processed, block.captured_at, process_ms, input_queue_ms, time.perf_counter())
                )
            except Exception:
                self.stats.mark_worker_error()

    def _put_output(self, block: OutputBlock) -> bool:
        try:
            self._output_queue.put_nowait(block)
            return True
        except queue.Full:
            dropped = self._drop_oldest(self._output_queue)
            if dropped is not None:
                self.stats.mark_output_drop(dropped.data.shape[0])
            try:
                self._output_queue.put_nowait(block)
                return True
            except queue.Full:
                self.stats.mark_output_drop(block.data.shape[0])
                return False

    @staticmethod
    def _drop_oldest(items: queue.Queue[Any]) -> Any | None:
        try:
            return items.get_nowait()
        except queue.Empty:
            return None


def coerce_output_block(block: np.ndarray, output_channels: int) -> np.ndarray:
    block = np.asarray(block, dtype=np.float32)
    if block.ndim == 1:
        block = block.reshape(-1, 1)
    if block.ndim != 2:
        raise ValueError(f"Backend returned invalid audio shape {block.shape}.")
    if block.shape[1] == output_channels:
        return block
    if output_channels == 1:
        return block.mean(axis=1, keepdims=True).astype(np.float32, copy=False)
    if block.shape[1] == 1:
        return np.repeat(block, output_channels, axis=1).astype(np.float32, copy=False)
    if block.shape[1] > output_channels:
        return block[:, :output_channels].astype(np.float32, copy=False)

    pad_width = output_channels - block.shape[1]
    padding = np.repeat(block[:, -1:], pad_width, axis=1)
    return np.concatenate([block, padding], axis=1).astype(np.float32, copy=False)


def parse_latency(value: str | None) -> str | float | None:
    if value is None or value == "":
        return None
    normalized = value.strip().lower()
    if normalized in {"low", "high"}:
        return normalized
    return float(normalized)


def format_stats(stats: dict[str, float | int]) -> str:
    parts = [
        f"elapsed={stats['elapsed_seconds']:.1f}s",
        f"latency_avg={stats['average_end_to_end_ms']:.1f}ms",
        f"latency_max={stats['max_end_to_end_ms']:.1f}ms",
        f"process_avg={stats['average_process_ms']:.2f}ms",
        f"queue=in:{stats.get('average_input_queue_ms', 0.0):.1f} out:{stats.get('average_output_queue_ms', 0.0):.1f}ms",
        f"pa=in:{stats.get('portaudio_input_latency_ms', 0.0):.1f} out:{stats.get('portaudio_output_latency_ms', 0.0):.1f}ms",
        f"underruns={stats['underruns']}",
        f"overruns={stats['overruns']}",
        f"drops=in:{stats['input_queue_drops']} out:{stats['output_queue_drops']}",
        f"dropped_frames={stats['dropped_frames']}",
        f"frames=in:{stats['frames_in']} out:{stats['frames_out']}",
    ]
    if "backend_chunks_processed" in stats:
        parts.extend(
            [
                f"gpu_chunks={stats['backend_chunks_processed']}",
                f"gpu_q={stats.get('backend_model_queue_depth', 0)}",
                f"gpu_avg={stats.get('backend_avg_model_ms', 0.0):.1f}ms",
                f"gpu_max={stats.get('backend_model_latency_max_ms', 0.0):.1f}ms",
                f"gpu_errors={stats.get('backend_errors', 0)}",
            ]
        )
    if "backend_target_gate" in stats:
        parts.extend(
            [
                f"target_score={stats.get('backend_target_score', 0.0):.3f}",
                f"target_sim={stats.get('backend_target_similarity', 0.0):.3f}",
                f"target_thr={stats.get('backend_target_threshold', 0.0):.3f}",
                f"target_avg={stats.get('backend_target_score_avg_ms', 0.0):.1f}ms",
            ]
        )
    if "backend_stream_frames" in stats:
        parts.extend(
            [
                f"stream_frames={stats['backend_stream_frames']}",
                f"frame_p95={stats.get('backend_frame_p95_ms', 0.0):.2f}ms",
                f"deadline_miss={stats.get('backend_deadline_misses', 0)}",
                f"model_delay={stats.get('backend_model_delay_ms', 0.0):.1f}ms",
                f"rtf={stats.get('backend_rtf', 0.0):.3f}",
                f"activity={stats.get('backend_target_activity', 0.0):.3f}",
            ]
        )
    return " ".join(parts)


def import_sounddevice() -> Any:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "The sounddevice package is required for live audio. "
            "Install the project with `python -m pip install -e .`."
        ) from exc
    return sd
