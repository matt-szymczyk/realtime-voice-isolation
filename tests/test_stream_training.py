import json

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from rvi.embedding import ECAPA_MODEL
from rvi.stream_model import StreamTseConfig, StreamTseModel
from rvi.stream_package import load_model_package, verify_model_package
from rvi.train_cli import main as train_main, stream_tse_loss


def training_config() -> StreamTseConfig:
    return StreamTseConfig(
        frame_size=8,
        encoder_kernel=16,
        encoder_channels=8,
        bottleneck_channels=6,
        hidden_channels=8,
        repeats=1,
        blocks_per_repeat=2,
        embedding_dim=4,
    )


def test_tiny_training_step_improves_loss() -> None:
    torch.manual_seed(1337)
    model = StreamTseModel(training_config())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    mixture = torch.randn(2, 64) * 0.1
    target = mixture.clone()
    target[1].zero_()
    embedding = torch.randn(2, 4)
    present = torch.tensor([1.0, 0.0])
    losses = []
    for _ in range(12):
        estimate, activity = model(mixture, embedding)
        loss, _ = stream_tse_loss(estimate, target, activity, present)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0]


def test_export_reload_and_cli_diagnostics_are_identical(tmp_path, capsys) -> None:
    torch.manual_seed(21)
    config = training_config()
    model = StreamTseModel(config).eval()
    checkpoint = tmp_path / "best.pt"
    package = tmp_path / "package"
    torch.save(
        {
            "model_config": config.to_dict(),
            "model": model.state_dict(),
            "validation": {"si_sdri_db": 8.5, "absent_attenuation_db": 36.0},
        },
        checkpoint,
    )
    assert train_main(["export", "--checkpoint", str(checkpoint), "--output-dir", str(package)]) == 0
    manifest = verify_model_package(package)
    assert manifest.license == "MIT"
    reloaded, _ = load_model_package(package, device="cpu")
    mixture = torch.randn(1, 64)
    embedding = torch.randn(1, 4)
    with torch.inference_mode():
        expected, _ = model(mixture, embedding)
        actual, _ = reloaded(mixture, embedding)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    from rvi.cli import main as rvi_main

    assert rvi_main(["doctor-stream", "--model", str(package), "--json"]) == 0
    diagnostics = json.loads(capsys.readouterr().out.split("\n", 1)[1])
    assert diagnostics["model_valid"] is True
    assert rvi_main(["latency-probe", "--model", str(package)]) == 0
