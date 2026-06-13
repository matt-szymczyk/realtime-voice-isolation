import numpy as np

from rvi.backends import BackendConfig, GainGateBackend, PassthroughBackend, create_backend


def test_passthrough_returns_audio_block() -> None:
    block = np.ones((8, 1), dtype=np.float32) * 0.25

    processed = PassthroughBackend().process(block)

    np.testing.assert_array_equal(processed, block)


def test_gain_gate_reduces_quiet_blocks() -> None:
    config = BackendConfig(gate_threshold_db=-20, gate_floor_db=-80, samplerate=48_000, blocksize=480)
    backend = GainGateBackend(config)
    quiet = np.ones((480, 1), dtype=np.float32) * 0.001

    processed = backend.process(quiet)

    assert float(np.max(np.abs(processed))) < 0.001


def test_create_backend_rejects_unknown_backend() -> None:
    config = BackendConfig()

    try:
        create_backend("missing", config=config)
    except ValueError as exc:
        assert "Available backends" in str(exc)
    else:
        raise AssertionError("create_backend should reject unknown backends")
