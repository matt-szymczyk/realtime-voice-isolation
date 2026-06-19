from __future__ import annotations

import queue
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import numpy as np


@dataclass(frozen=True, slots=True)
class RecordingResult:
    audio: np.ndarray
    samplerate: int
    frames_recorded: int
    dropped_blocks: int
    input_overflows: int


class RecordingProgressCallback(Protocol):
    def __call__(self, elapsed_seconds: float, phase: str) -> None:
        """Receive elapsed time and the active capture phase."""


def record_audio(
    *,
    duration_seconds: float,
    samplerate: int,
    channels: int,
    blocksize: int,
    input_device: int | None = None,
    noise_seconds: float | None = None,
    phase_resolver: Callable[[float], str] | None = None,
    progress_callback: RecordingProgressCallback | None = None,
) -> RecordingResult:
    if duration_seconds <= 0:
        raise ValueError("duration must be greater than zero.")
    if samplerate <= 0:
        raise ValueError("samplerate must be greater than zero.")
    if channels <= 0:
        raise ValueError("channels must be greater than zero.")
    if blocksize <= 0:
        raise ValueError("blocksize must be greater than zero.")
    if noise_seconds is not None and noise_seconds < 0:
        raise ValueError("noise_seconds must be zero or greater.")

    sd = import_sounddevice()
    blocks: queue.Queue[np.ndarray] = queue.Queue(maxsize=128)
    dropped_blocks = 0
    input_overflows = 0

    def callback(indata: np.ndarray, frames: int, _time: Any, status: Any) -> None:
        nonlocal dropped_blocks, input_overflows
        if getattr(status, "input_overflow", False):
            input_overflows += 1
        try:
            blocks.put_nowait(indata.copy())
        except queue.Full:
            dropped_blocks += 1

    started = time.perf_counter()
    deadline = started + duration_seconds
    recorded: list[np.ndarray] = []
    last_phase: str | None = None
    last_reported_second = -1
    with sd.InputStream(
        device=input_device,
        channels=channels,
        samplerate=samplerate,
        blocksize=blocksize,
        dtype="float32",
        callback=callback,
    ):
        while time.perf_counter() < deadline:
            now = time.perf_counter()
            elapsed = min(duration_seconds, max(0.0, now - started))
            phase = phase_resolver(elapsed) if phase_resolver is not None else capture_phase(elapsed, noise_seconds)
            reported_second = int(elapsed)
            if progress_callback is not None and (
                phase != last_phase or reported_second != last_reported_second
            ):
                progress_callback(elapsed, phase)
                last_phase = phase
                last_reported_second = reported_second
            timeout = max(0.01, min(0.2, deadline - now))
            try:
                recorded.append(blocks.get(timeout=timeout))
            except queue.Empty:
                continue

    if (
        progress_callback is not None
        and phase_resolver is None
        and noise_seconds is not None
        and duration_seconds >= noise_seconds
        and last_phase != "voice"
    ):
        progress_callback(noise_seconds, "voice")
    if progress_callback is not None:
        progress_callback(duration_seconds, "done")

    while True:
        try:
            recorded.append(blocks.get_nowait())
        except queue.Empty:
            break

    if recorded:
        audio = np.concatenate(recorded, axis=0)
    else:
        audio = np.zeros((0, channels), dtype=np.float32)

    target_frames = int(round(duration_seconds * samplerate))
    audio = audio[:target_frames]
    return RecordingResult(
        audio=audio,
        samplerate=samplerate,
        frames_recorded=int(audio.shape[0]),
        dropped_blocks=dropped_blocks,
        input_overflows=input_overflows,
    )


def capture_phase(elapsed_seconds: float, noise_seconds: float | None) -> str:
    if noise_seconds is None:
        return "recording"
    if elapsed_seconds < noise_seconds:
        return "noise"
    return "voice"


def import_sounddevice() -> Any:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "The sounddevice package is required for recording. "
            "Install the project with `python -m pip install -e .`."
        ) from exc
    return sd
