from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np

from rvi.profile import ENROLLMENT_AUDIO_SAMPLERATE, SpeakerEmbedding, ensure_2d_float32, resample_mono


ECAPA_MODEL = "speechbrain/spkrec-ecapa-voxceleb"


class EcapaEncoder:
    def __init__(self, *, device: str = "cuda:0") -> None:
        self._torch = _import_torch()
        encoder_class = _import_speechbrain_encoder()
        self._device = device
        self._classifier = encoder_class.from_hparams(source=ECAPA_MODEL, run_opts={"device": device})

    def encode(self, audio: np.ndarray, *, samplerate: int) -> np.ndarray:
        mono = ensure_2d_float32(audio).mean(axis=1)
        mono = resample_mono(
            mono,
            source_samplerate=samplerate,
            target_samplerate=ENROLLMENT_AUDIO_SAMPLERATE,
        )
        signal = self._torch.from_numpy(mono.astype(np.float32, copy=False)).unsqueeze(0).to(self._device)
        with self._torch.no_grad():
            return self._classifier.encode_batch(signal).squeeze().detach().cpu().numpy()


def compute_ecapa_embedding(
    audio: np.ndarray,
    *,
    samplerate: int,
    device: str = "cuda:0",
) -> SpeakerEmbedding:
    encoder = EcapaEncoder(device=device)
    embedding = encoder.encode(audio, samplerate=samplerate)
    vector = [float(value) for value in np.asarray(embedding, dtype=np.float32).reshape(-1)]
    return SpeakerEmbedding(
        model=ECAPA_MODEL,
        device=device,
        samplerate=ENROLLMENT_AUDIO_SAMPLERATE,
        dimensions=len(vector),
        vector=vector,
    )


def cosine_similarity(left: np.ndarray | list[float], right: np.ndarray | list[float]) -> float:
    left_array = np.asarray(left, dtype=np.float32).reshape(-1)
    right_array = np.asarray(right, dtype=np.float32).reshape(-1)
    if left_array.shape != right_array.shape or left_array.size == 0:
        return 0.0
    denominator = float(np.linalg.norm(left_array) * np.linalg.norm(right_array))
    if denominator <= 1e-12:
        return 0.0
    return float(np.dot(left_array, right_array) / denominator)


def gpu_diagnostics() -> dict[str, Any]:
    diagnostics: dict[str, Any] = {
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "torch_version": None,
        "cuda_available": False,
        "cuda_device_count": 0,
        "cuda_devices": [],
        "clearvoice_installed": importlib.util.find_spec("clearvoice") is not None,
        "speechbrain_installed": importlib.util.find_spec("speechbrain") is not None,
        "missing": [],
    }
    if diagnostics["torch_installed"]:
        try:
            torch = _import_torch()
            diagnostics["torch_version"] = getattr(torch, "__version__", None)
            diagnostics["torch_cuda_version"] = getattr(torch.version, "cuda", None)
            diagnostics["cuda_available"] = bool(torch.cuda.is_available())
            diagnostics["cuda_device_count"] = int(torch.cuda.device_count()) if diagnostics["cuda_available"] else 0
            diagnostics["cuda_devices"] = [
                torch.cuda.get_device_name(index) for index in range(diagnostics["cuda_device_count"])
            ]
        except Exception as exc:
            diagnostics["torch_error"] = str(exc)

    if not diagnostics["torch_installed"]:
        diagnostics["missing"].append("torch")
    if not diagnostics["cuda_available"]:
        diagnostics["missing"].append("cuda")
    if not diagnostics["clearvoice_installed"]:
        diagnostics["missing"].append("clearvoice")
    if not diagnostics["speechbrain_installed"]:
        diagnostics["missing"].append("speechbrain")
    return diagnostics


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Torch is required for ECAPA embeddings. Install `.[gpu]`.") from exc
    return torch


def _import_speechbrain_encoder() -> Any:
    try:
        from speechbrain.inference.speaker import EncoderClassifier

        return EncoderClassifier
    except ImportError:
        try:
            from speechbrain.pretrained import EncoderClassifier

            return EncoderClassifier
        except ImportError as exc:
            raise RuntimeError(
                "SpeechBrain is required for ECAPA embeddings. Install `.[gpu]`."
            ) from exc
