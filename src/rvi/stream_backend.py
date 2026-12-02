from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from rvi.profile import VoiceProfile, ensure_2d_float32
from rvi.stream_package import load_model_package, verify_model_package
from rvi.stream_resample import CausalFIRDecimator3, CausalFIRInterpolator3


class StreamTseBackend:
    name = "stream-tse"

    def __init__(self, profile: VoiceProfile | None, config: Any) -> None:
        if config.samplerate != 48_000:
            raise ValueError("stream-tse alpha requires --samplerate 48000.")
        if profile is None or profile.embedding is None:
            raise ValueError("stream-tse requires a v2 profile with an ECAPA embedding.")
        if not config.model_path:
            raise ValueError("stream-tse requires --model <model-package-directory>.")
        self._torch = self._import_torch()
        self._model, self._manifest = load_model_package(config.model_path, device=config.device)
        if profile.embedding.model != self._manifest.embedding_model:
            raise ValueError(
                f"Profile embedding model {profile.embedding.model!r} does not match "
                f"package requirement {self._manifest.embedding_model!r}."
            )
        if profile.embedding.dimensions != self._manifest.embedding_dimensions:
            raise ValueError(
                f"Profile embedding has {profile.embedding.dimensions} dimensions; "
                f"package expects {self._manifest.embedding_dimensions}."
            )
        from rvi.stream_model import StreamTseSession

        embedding = self._torch.tensor(profile.embedding.vector, dtype=self._torch.float32)
        self._session = StreamTseSession(self._model, embedding, device=config.device)
        self._session.enable_cuda_graph()
        self._down = CausalFIRDecimator3()
        self._up = CausalFIRInterpolator3()
        self._input_16k = np.zeros(0, dtype=np.float32)
        self._output_48k = np.zeros(0, dtype=np.float32)
        self._frame_times_ms: deque[float] = deque(maxlen=4096)
        self._frames = 0
        self._deadline_misses = 0
        self._errors = 0
        self._last_activity = 0.0
        self._device = config.device

    @staticmethod
    def _import_torch():
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("stream-tse requires Torch. Install `.[stream]`.") from exc
        return torch

    @property
    def algorithmic_delay_ms(self) -> float:
        model_ms = 1000.0 * self._manifest.algorithmic_delay_samples / self._manifest.sample_rate
        fir_ms = 1000.0 * (self._down.delay_input_samples + self._up.delay_output_samples) / 48_000
        return model_ms + fir_ms

    def process(self, block: np.ndarray) -> np.ndarray:
        block = ensure_2d_float32(block)
        mono = block.mean(axis=1)
        self._input_16k = np.concatenate([self._input_16k, self._down.process(mono)])
        frame_size = self._session.frame_size
        while self._input_16k.size >= frame_size:
            frame = self._input_16k[:frame_size]
            self._input_16k = self._input_16k[frame_size:]
            started = time.perf_counter()
            try:
                tensor = self._torch.from_numpy(frame).to(self._session.device)
                output = self._session.process_frame(tensor).detach().cpu().numpy()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self._frame_times_ms.append(elapsed_ms)
                self._frames += 1
                self._deadline_misses += int(elapsed_ms > 10.0)
                self._last_activity = self._session.last_activity
                self._output_48k = np.concatenate([self._output_48k, self._up.process(output)])
            except Exception:
                self._errors += 1
                raise
        frames = block.shape[0]
        if self._output_48k.size < frames:
            self._output_48k = np.pad(self._output_48k, (0, frames - self._output_48k.size))
        output = self._output_48k[:frames]
        self._output_48k = self._output_48k[frames:]
        return np.clip(output, -1.0, 1.0).reshape(-1, 1).astype(np.float32)

    def process_offline(self, audio: np.ndarray) -> np.ndarray:
        audio = ensure_2d_float32(audio)
        outputs = [self.process(audio[start : start + 480]) for start in range(0, len(audio), 480)]
        return np.concatenate(outputs, axis=0)[: len(audio)] if outputs else np.zeros((0, 1), dtype=np.float32)

    def reset(self) -> None:
        self._session.reset()
        self._down.reset()
        self._up.reset()
        self._input_16k = np.zeros(0, dtype=np.float32)
        self._output_48k = np.zeros(0, dtype=np.float32)

    def stats_snapshot(self) -> dict[str, float | int]:
        values = np.asarray(self._frame_times_ms, dtype=np.float64)
        stats: dict[str, float | int] = {
            "backend_stream_frames": self._frames,
            "backend_frame_p50_ms": float(np.percentile(values, 50)) if values.size else 0.0,
            "backend_frame_p95_ms": float(np.percentile(values, 95)) if values.size else 0.0,
            "backend_deadline_misses": self._deadline_misses,
            "backend_errors": self._errors,
            "backend_model_delay_ms": self.algorithmic_delay_ms,
            "backend_rtf": float(np.sum(values) / max(self._frames * 10.0, 1e-9)),
            "backend_target_activity": self._last_activity,
            "backend_state_resets": self._session.state_resets,
        }
        if self._session.device.type == "cuda":
            stats["backend_gpu_memory_mb"] = self._torch.cuda.max_memory_allocated(self._session.device) / 2**20
        return stats

    def close(self) -> None:
        return None


def stream_diagnostics(model_path: str | Path | None = None) -> dict[str, Any]:
    import importlib.util

    result: dict[str, Any] = {
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "safetensors_installed": importlib.util.find_spec("safetensors") is not None,
        "model": str(model_path) if model_path else None,
        "model_valid": False,
        "missing": [],
    }
    if not result["torch_installed"]:
        result["missing"].append("torch")
    if not result["safetensors_installed"]:
        result["missing"].append("safetensors")
    if model_path:
        try:
            manifest = verify_model_package(model_path)
            result["model_valid"] = True
            result["manifest"] = manifest.__dict__ if hasattr(manifest, "__dict__") else {
                field: getattr(manifest, field) for field in manifest.__dataclass_fields__
            }
        except Exception as exc:
            result["model_error"] = str(exc)
    return result
