import numpy as np

from rvi.backends import (
    BackendConfig,
    GainGateBackend,
    GpuCascadeBackend,
    GpuCascadeGateBackend,
    GpuCascadeTargetGateBackend,
    PassthroughBackend,
    available_backend_names,
    create_backend,
)
from rvi.activity import WindowActivityScore
from rvi.profile import create_voice_profile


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


def test_gpu_cascade_gate_is_listed() -> None:
    assert "gpu-cascade-gate" in available_backend_names()
    assert "gpu-cascade-target-gate" in available_backend_names()


def test_gpu_cascade_offline_uses_chunk_runner() -> None:
    class FakeRunner:
        def __init__(self) -> None:
            self.calls = 0
            self.closed = False

        def process_chunk(self, chunk: np.ndarray, *, samplerate: int) -> np.ndarray:
            self.calls += 1
            assert samplerate == 1000
            return chunk * 0.5

        def close(self) -> None:
            self.closed = True

    audio = np.ones((100, 1), dtype=np.float32) * 0.2
    profile = create_voice_profile(audio, samplerate=1000)
    runner = FakeRunner()
    backend = GpuCascadeBackend(
        profile,
        BackendConfig(samplerate=1000, blocksize=10, chunk_ms=20, overlap_ms=10),
        runner=runner,
    )

    try:
        processed = backend.process_offline(audio)
        stats = backend.stats_snapshot()
    finally:
        backend.close()

    assert runner.calls > 0
    assert runner.closed
    assert processed.shape == audio.shape
    np.testing.assert_allclose(processed, audio * 0.5)
    assert stats["backend_chunks_processed"] > 0


def test_gpu_cascade_gate_applies_post_gate_offline() -> None:
    class FakeRunner:
        def process_chunk(self, chunk: np.ndarray, *, samplerate: int) -> np.ndarray:
            del samplerate
            return chunk

        def close(self) -> None:
            return None

    quiet = np.ones((50, 1), dtype=np.float32) * 0.001
    voice = np.ones((50, 1), dtype=np.float32) * 0.25
    audio = np.concatenate([quiet, voice], axis=0)
    profile = create_voice_profile(voice, samplerate=1000)
    backend = GpuCascadeGateBackend(
        profile,
        BackendConfig(
            samplerate=1000,
            blocksize=10,
            chunk_ms=20,
            overlap_ms=0,
            gate_threshold_db=-30,
            gate_floor_db=-80,
            gate_attack_ms=0,
            gate_release_ms=0,
        ),
        runner=FakeRunner(),
    )

    try:
        processed = backend.process_offline(audio)
        stats = backend.stats_snapshot()
    finally:
        backend.close()

    assert processed.shape == audio.shape
    assert float(np.max(np.abs(processed[:50]))) < 0.001
    assert float(np.max(np.abs(processed[50:]))) > 0.1
    assert stats["backend_hybrid_gate"] == 1


def test_gpu_cascade_target_gate_applies_activity_gate_offline() -> None:
    class FakeRunner:
        def process_chunk(self, chunk: np.ndarray, *, samplerate: int) -> np.ndarray:
            del samplerate
            return chunk

        def close(self) -> None:
            return None

    class FakeActivityScorer:
        def score(self, audio: np.ndarray, *, samplerate: int) -> WindowActivityScore:
            del samplerate
            is_active = float(np.max(np.abs(audio))) > 0.1
            return WindowActivityScore(
                rms_db=-20.0 if is_active else -80.0,
                energy_score=1.0 if is_active else 0.0,
                similarity=0.9 if is_active else 0.1,
                target_score=0.9 if is_active else 0.1,
            )

        def close(self) -> None:
            return None

    quiet = np.ones((50, 1), dtype=np.float32) * 0.001
    voice = np.ones((50, 1), dtype=np.float32) * 0.25
    audio = np.concatenate([quiet, voice], axis=0)
    profile = create_voice_profile(voice, samplerate=1000)
    backend = GpuCascadeTargetGateBackend(
        profile,
        BackendConfig(
            samplerate=1000,
            blocksize=10,
            chunk_ms=20,
            overlap_ms=0,
            target_threshold=0.5,
            target_window_ms=20,
            target_hop_ms=10,
            target_attack_ms=0,
            target_release_ms=0,
            target_hangover_ms=0,
            target_floor_db=-80,
        ),
        runner=FakeRunner(),
        activity_scorer=FakeActivityScorer(),
    )

    try:
        processed = backend.process_offline(audio)
        stats = backend.stats_snapshot()
    finally:
        backend.close()

    assert processed.shape == audio.shape
    assert float(np.max(np.abs(processed[:40]))) < 0.001
    assert float(np.mean(np.abs(processed[60:]))) > 0.1
    assert stats["backend_target_gate"] == 1
