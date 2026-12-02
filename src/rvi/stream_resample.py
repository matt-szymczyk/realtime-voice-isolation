from __future__ import annotations

import numpy as np


def design_lowpass_fir(taps: int = 63, cutoff: float = 0.15) -> np.ndarray:
    """Return a deterministic odd-length low-pass FIR for 3:1 conversion."""
    if taps < 3 or taps % 2 == 0:
        raise ValueError("taps must be an odd integer greater than one.")
    if not 0.0 < cutoff < 0.5:
        raise ValueError("cutoff must be between zero and Nyquist.")
    positions = np.arange(taps, dtype=np.float64) - (taps - 1) / 2.0
    kernel = 2.0 * cutoff * np.sinc(2.0 * cutoff * positions)
    kernel *= np.hamming(taps)
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


class CausalFIRDecimator3:
    def __init__(self, taps: np.ndarray | None = None) -> None:
        self.taps = np.asarray(taps if taps is not None else design_lowpass_fir(), dtype=np.float32)
        self.reset()

    @property
    def delay_input_samples(self) -> int:
        return (len(self.taps) - 1) // 2

    def reset(self) -> None:
        self._history = np.zeros(len(self.taps) - 1, dtype=np.float32)
        self._samples_seen = 0

    def process(self, audio: np.ndarray) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return np.zeros(0, dtype=np.float32)
        extended = np.concatenate([self._history, audio])
        filtered = np.convolve(extended, self.taps, mode="valid").astype(np.float32)
        indices = np.arange(self._samples_seen, self._samples_seen + audio.size)
        output = filtered[indices % 3 == 2]
        self._history = extended[-(len(self.taps) - 1) :].copy()
        self._samples_seen += audio.size
        return output.astype(np.float32, copy=False)


class CausalFIRInterpolator3:
    def __init__(self, taps: np.ndarray | None = None) -> None:
        base = np.asarray(taps if taps is not None else design_lowpass_fir(), dtype=np.float32)
        self.taps = base * 3.0
        self.reset()

    @property
    def delay_output_samples(self) -> int:
        return (len(self.taps) - 1) // 2

    def reset(self) -> None:
        self._history = np.zeros(len(self.taps) - 1, dtype=np.float32)

    def process(self, audio: np.ndarray) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return np.zeros(0, dtype=np.float32)
        upsampled = np.zeros(audio.size * 3, dtype=np.float32)
        upsampled[::3] = audio
        extended = np.concatenate([self._history, upsampled])
        output = np.convolve(extended, self.taps, mode="valid").astype(np.float32)
        self._history = extended[-(len(self.taps) - 1) :].copy()
        return output


def resample_48k_to_16k(audio: np.ndarray) -> np.ndarray:
    return CausalFIRDecimator3().process(audio)


def resample_16k_to_48k(audio: np.ndarray) -> np.ndarray:
    return CausalFIRInterpolator3().process(audio)
