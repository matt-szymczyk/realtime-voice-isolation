import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

from rvi.audio import PipelineStats, RealTimePipeline, coerce_output_block
from rvi.backends import PassthroughBackend


def test_coerce_mono_to_stereo() -> None:
    block = np.array([[0.1], [0.2]], dtype=np.float32)

    output = coerce_output_block(block, 2)

    assert output.shape == (2, 2)
    np.testing.assert_array_equal(output[:, 0], block[:, 0])
    np.testing.assert_array_equal(output[:, 1], block[:, 0])


def test_coerce_stereo_to_mono() -> None:
    block = np.array([[0.0, 1.0], [0.5, 1.0]], dtype=np.float32)

    output = coerce_output_block(block, 1)

    assert output.shape == (2, 1)
    np.testing.assert_allclose(output[:, 0], [0.5, 0.75])


def test_stats_count_dropped_frames() -> None:
    stats = PipelineStats()

    stats.mark_input_drop(480)
    stats.mark_output_drop(960)

    snapshot = stats.snapshot()
    assert snapshot["input_queue_drops"] == 1
    assert snapshot["output_queue_drops"] == 1
    assert snapshot["dropped_frames"] == 1440


def test_pipeline_runs_callback_and_worker_with_synthetic_stream(monkeypatch) -> None:
    fake_streams = []

    class FakeStream:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.started = False
            self.closed = False
            self._running = threading.Event()
            self._thread: threading.Thread | None = None
            fake_streams.append(self)

        def start(self) -> None:
            self.started = True
            self._running.set()
            self._thread = threading.Thread(target=self._drive_callbacks, daemon=True)
            self._thread.start()

        def stop(self) -> None:
            self._running.clear()
            if self._thread is not None:
                self._thread.join(timeout=1.0)

        def close(self) -> None:
            self.closed = True

        def _drive_callbacks(self) -> None:
            callback = self.kwargs["callback"]
            frames = self.kwargs["blocksize"]
            input_channels, output_channels = self.kwargs["channels"]
            phase = 0
            while self._running.is_set():
                t = (np.arange(frames, dtype=np.float32) + phase) / frames
                indata = (0.05 * np.sin(2 * np.pi * t)).reshape(frames, 1)
                if input_channels > 1:
                    indata = np.repeat(indata, input_channels, axis=1)
                outdata = np.zeros((frames, output_channels), dtype=np.float32)
                callback(indata.astype(np.float32), outdata, frames, None, None)
                phase += frames
                time.sleep(0.001)

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(Stream=FakeStream))
    pipeline = RealTimePipeline(
        backend=PassthroughBackend(),
        input_device=None,
        output_device=None,
        samplerate=16_000,
        blocksize=64,
        input_channels=1,
        output_channels=1,
        queue_ms=1000,
    )

    pipeline.start()
    time.sleep(0.05)
    pipeline.stop()

    snapshot = pipeline.stats.snapshot()
    assert fake_streams[0].started
    assert fake_streams[0].closed
    assert snapshot["input_blocks"] > 0
    assert snapshot["output_blocks"] > 0
    assert snapshot["worker_errors"] == 0
    assert snapshot["dropped_frames"] == 0
