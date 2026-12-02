import numpy as np

from rvi.stream_resample import CausalFIRDecimator3, CausalFIRInterpolator3


def test_streaming_decimator_matches_single_batch() -> None:
    rng = np.random.default_rng(12)
    audio = rng.normal(0, 0.1, 4800).astype(np.float32)
    batch = CausalFIRDecimator3().process(audio)
    stream = CausalFIRDecimator3()
    chunks = [stream.process(audio[start : start + size]) for start, size in ((0, 17), (17, 463), (480, 1321), (1801, 2999))]
    np.testing.assert_allclose(np.concatenate(chunks), batch, atol=1e-7)


def test_streaming_interpolator_matches_single_batch() -> None:
    rng = np.random.default_rng(13)
    audio = rng.normal(0, 0.1, 1600).astype(np.float32)
    batch = CausalFIRInterpolator3().process(audio)
    stream = CausalFIRInterpolator3()
    chunks = [stream.process(audio[:11]), stream.process(audio[11:527]), stream.process(audio[527:])]
    np.testing.assert_allclose(np.concatenate(chunks), batch, atol=1e-7)


def test_480_device_frames_map_to_160_model_frames() -> None:
    down = CausalFIRDecimator3()
    up = CausalFIRInterpolator3()
    assert down.process(np.zeros(480, dtype=np.float32)).shape == (160,)
    assert up.process(np.zeros(160, dtype=np.float32)).shape == (480,)
