import importlib.util

import pytest


torch = pytest.importorskip("torch")

from rvi.stream_model import StreamTseConfig, StreamTseModel, StreamTseSession


def tiny_config() -> StreamTseConfig:
    return StreamTseConfig(
        sample_rate=16000,
        frame_size=8,
        encoder_kernel=16,
        encoder_channels=12,
        bottleneck_channels=8,
        hidden_channels=10,
        repeats=2,
        blocks_per_repeat=3,
        embedding_dim=4,
        tcn_kernel=3,
    )


def test_sequence_and_stateful_frame_inference_match() -> None:
    torch.manual_seed(4)
    model = StreamTseModel(tiny_config()).eval()
    audio = torch.randn(1, 8 * 9)
    embedding = torch.randn(1, 4)
    with torch.inference_mode():
        sequence, _ = model(audio, embedding)
        session = StreamTseSession(model, embedding[0], device="cpu")
        frames = [session.process_frame(audio[0, start : start + 8]) for start in range(0, audio.shape[-1], 8)]
    torch.testing.assert_close(torch.cat(frames), sequence[0], atol=1e-5, rtol=1e-5)


def test_causal_model_has_no_future_leakage() -> None:
    torch.manual_seed(5)
    model = StreamTseModel(tiny_config()).eval()
    embedding = torch.randn(1, 4)
    left = torch.randn(1, 64)
    right = left.clone()
    right[:, 40:] = torch.randn_like(right[:, 40:])
    with torch.inference_mode():
        left_out, _ = model(left, embedding)
        right_out, _ = model(right, embedding)
    torch.testing.assert_close(left_out[:, :40], right_out[:, :40], atol=1e-6, rtol=1e-6)


def test_reset_removes_prior_audio_state() -> None:
    torch.manual_seed(6)
    model = StreamTseModel(tiny_config()).eval()
    embedding = torch.randn(4)
    session = StreamTseSession(model, embedding, device="cpu")
    reference = session.process_frame(torch.zeros(8)).clone()
    session.process_frame(torch.ones(8))
    session.reset()
    after_reset = session.process_frame(torch.zeros(8))
    torch.testing.assert_close(after_reset, reference, atol=1e-7, rtol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_graph_replay_matches_eager_state() -> None:
    torch.manual_seed(7)
    model = StreamTseModel(tiny_config()).cuda().eval()
    embedding = torch.randn(4, device="cuda")
    eager = StreamTseSession(model, embedding, device="cuda:0")
    graphed = StreamTseSession(model, embedding, device="cuda:0")
    graphed.enable_cuda_graph()
    frames = [torch.randn(8, device="cuda") for _ in range(5)]
    eager_output = torch.cat([eager.process_frame(frame).clone() for frame in frames])
    graph_output = torch.cat([graphed.process_frame(frame).clone() for frame in frames])
    torch.testing.assert_close(graph_output, eager_output, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(importlib.util.find_spec("safetensors") is None, reason="safetensors not installed")
def test_model_package_hash_and_embedding_contract(tmp_path) -> None:
    import json
    from safetensors.torch import save_file
    from rvi.embedding import ECAPA_MODEL
    from rvi.stream_package import PACKAGE_FORMAT, PACKAGE_VERSION, verify_model_package, write_checksums

    model = StreamTseModel(tiny_config())
    save_file(model.state_dict(), str(tmp_path / "model.safetensors"))
    manifest = {
        "format": PACKAGE_FORMAT,
        "format_version": PACKAGE_VERSION,
        "architecture": "causal-conv-tasnet-tcn",
        "model_config": tiny_config().to_dict(),
        "sample_rate": 16000,
        "frame_size": 8,
        "algorithmic_delay_samples": 16,
        "embedding_model": ECAPA_MODEL,
        "embedding_dimensions": 4,
        "license": "MIT",
        "training_data": [],
        "metrics": {},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "MODEL_CARD.md").write_text("test", encoding="utf-8")
    (tmp_path / "LICENSE").write_text("MIT License", encoding="utf-8")
    write_checksums(tmp_path, ["manifest.json", "model.safetensors", "MODEL_CARD.md", "LICENSE"])
    assert verify_model_package(tmp_path).embedding_dimensions == 4
    (tmp_path / "MODEL_CARD.md").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_model_package(tmp_path)


def test_stream_backend_loads_verified_package(tmp_path) -> None:
    import json
    from types import SimpleNamespace
    from safetensors.torch import save_file
    import numpy as np
    from rvi.embedding import ECAPA_MODEL
    from rvi.profile import SpeakerEmbedding, create_voice_profile
    from rvi.stream_backend import StreamTseBackend
    from rvi.stream_package import PACKAGE_FORMAT, PACKAGE_VERSION, write_checksums

    config = tiny_config()
    model = StreamTseModel(config)
    save_file(model.state_dict(), str(tmp_path / "model.safetensors"))
    manifest = {
        "format": PACKAGE_FORMAT,
        "format_version": PACKAGE_VERSION,
        "architecture": "causal-conv-tasnet-tcn",
        "model_config": config.to_dict(),
        "sample_rate": 16000,
        "frame_size": config.frame_size,
        "algorithmic_delay_samples": model.algorithmic_delay_samples,
        "embedding_model": ECAPA_MODEL,
        "embedding_dimensions": 4,
        "license": "MIT",
        "training_data": [],
        "metrics": {},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "MODEL_CARD.md").write_text("test", encoding="utf-8")
    (tmp_path / "LICENSE").write_text("MIT License", encoding="utf-8")
    write_checksums(tmp_path, ["manifest.json", "model.safetensors", "MODEL_CARD.md", "LICENSE"])
    profile = create_voice_profile(
        np.zeros((1600, 1), dtype=np.float32),
        samplerate=16000,
        embedding=SpeakerEmbedding(ECAPA_MODEL, "cpu", 16000, 4, [0.1, 0.2, 0.3, 0.4]),
    )
    backend = StreamTseBackend(
        profile,
        SimpleNamespace(samplerate=48000, model_path=str(tmp_path), device="cpu"),
    )
    output = backend.process(np.zeros((480, 1), dtype=np.float32))
    stats = backend.stats_snapshot()
    assert output.shape == (480, 1)
    assert stats["backend_stream_frames"] == 20
    assert stats["backend_errors"] == 0
