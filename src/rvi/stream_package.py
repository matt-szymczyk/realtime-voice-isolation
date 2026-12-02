from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PACKAGE_FORMAT = "rvi.stream-tse"
PACKAGE_VERSION = 1
REQUIRED_FILES = ("manifest.json", "model.safetensors", "checksums.json", "MODEL_CARD.md", "LICENSE")


@dataclass(frozen=True, slots=True)
class StreamModelManifest:
    format: str
    format_version: int
    architecture: str
    model_config: dict[str, int]
    sample_rate: int
    frame_size: int
    algorithmic_delay_samples: int
    embedding_model: str
    embedding_dimensions: int
    license: str
    training_data: list[dict[str, str]]
    metrics: dict[str, float]
    artifacts: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StreamModelManifest":
        return cls(**payload)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_package(path: str | Path) -> StreamModelManifest:
    root = Path(path)
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    if missing:
        raise ValueError(f"Incomplete Stream-TSE model package; missing: {', '.join(missing)}.")
    manifest = StreamModelManifest.from_dict(json.loads((root / "manifest.json").read_text(encoding="utf-8")))
    if manifest.format != PACKAGE_FORMAT or manifest.format_version != PACKAGE_VERSION:
        raise ValueError("Unsupported Stream-TSE model package format.")
    if manifest.license != "MIT":
        raise ValueError(f"Stream-TSE alpha accepts MIT model weights, found {manifest.license!r}.")
    if manifest.architecture != "causal-conv-tasnet-tcn":
        raise ValueError(f"Unsupported Stream-TSE architecture {manifest.architecture!r}.")
    if manifest.sample_rate <= 0 or manifest.frame_size <= 0 or manifest.algorithmic_delay_samples < 0:
        raise ValueError("Invalid Stream-TSE sample rate, frame size, or delay in manifest.")
    if manifest.embedding_dimensions <= 0 or not manifest.embedding_model:
        raise ValueError("Invalid Stream-TSE embedding contract in manifest.")
    if manifest.model_config.get("sample_rate") != manifest.sample_rate:
        raise ValueError("Manifest sample rate does not match model_config.")
    if manifest.model_config.get("frame_size") != manifest.frame_size:
        raise ValueError("Manifest frame size does not match model_config.")
    if manifest.model_config.get("embedding_dim") != manifest.embedding_dimensions:
        raise ValueError("Manifest embedding dimensions do not match model_config.")
    if "MIT License" not in (root / "LICENSE").read_text(encoding="utf-8"):
        raise ValueError("Model package LICENSE is not the expected MIT license text.")
    checksums = json.loads((root / "checksums.json").read_text(encoding="utf-8"))
    for name, expected in checksums.items():
        actual = sha256_file(root / name)
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {name}: expected {expected}, got {actual}.")
    for name, expected in manifest.artifacts.items():
        if sha256_file(root / name) != expected:
            raise ValueError(f"Manifest artifact hash mismatch for {name}.")
    return manifest


def load_model_package(path: str | Path, *, device: str):
    manifest = verify_model_package(path)
    try:
        import torch
        from safetensors.torch import load_file
    except ImportError as exc:
        raise RuntimeError("stream-tse requires Torch and safetensors. Install `.[stream]`.") from exc
    from rvi.stream_model import StreamTseConfig, StreamTseModel

    model = StreamTseModel(StreamTseConfig.from_dict(manifest.model_config))
    model.load_state_dict(load_file(str(Path(path) / "model.safetensors"), device=device), strict=True)
    return model.to(torch.device(device)).eval(), manifest


def write_checksums(path: str | Path, names: list[str]) -> None:
    root = Path(path)
    payload = {name: sha256_file(root / name) for name in names}
    (root / "checksums.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
