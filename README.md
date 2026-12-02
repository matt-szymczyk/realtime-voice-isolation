# Realtime Voice Isolation

Keep one enrolled speaker audible in a live microphone feed, even when other people or background audio are present. Realtime Voice Isolation (RVI) is a Python prototype for local, target-speaker audio processing.

## How it works

The PortAudio callback moves audio through bounded queues. A worker runs the selected backend, so resampling and model inference stay off the callback. Stream-TSE uses a locally enrolled ECAPA speaker embedding and carries model state across 10 ms frames.

```mermaid
flowchart LR
    Mic[Microphone] --> Capture["PortAudio callback<br/>Capture"]
    Capture --> In[Input queue]
    In --> Worker["Audio worker<br/>Resample and run Stream-TSE"]
    Profile["Local voice profile<br/>ECAPA embedding"] --> Worker
    Worker --> Out[Output queue]
    Out --> Playback["PortAudio callback<br/>Playback"]
    Playback --> Headphones[Headphones]
```

## From the GPU baseline to streaming

| Backend | Design and status |
| --- | --- |
| Cascade with target-speaker gate | ClearVoice separates speech, then ECAPA similarity selects and gates the target. In one RTX 4090 room test, steady-state GPU chunk processing averaged roughly 708–810 ms, with 3–5 startup underruns and zero dropped frames. The 3 s chunks, 500 ms overlap, and 1 s gate window add buffering delay. [Test setup and observations](docs/known-good-rtx4090.md) |
| Stream-TSE alpha | A causal speaker-conditioned model consumes 10 ms frames and preserves state between calls. The alpha targets under 200 ms of software end-to-end latency. The frame duration describes the model input, and the 200 ms figure is an acceptance target. [Training, evaluation, and latency checks](docs/stream-tse-alpha.md) |

## Quick start

From the repository root on Windows with Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\rvi.exe backends
```

To check live audio, plug in headphones and choose the microphone and headphone device indices from the first command. Replace the quoted placeholders with those indices.

```powershell
.\.venv\Scripts\rvi.exe list-devices
.\.venv\Scripts\rvi.exe run --input "<mic>" --output "<headphones>" --backend passthrough --duration 10
```

The passthrough plays back your microphone directly. For target-speaker isolation, train and export a model package using the [Stream-TSE alpha guide](docs/stream-tse-alpha.md). The [CLI guide](docs/cli-guide.md) covers device setup, enrollment, and A/B benchmarking.

## Source and tests

The source distribution contains code, tests, and the training recipe. Train the Stream-TSE weights locally with your own copy of the datasets. Keep voice profiles private. A `.rvi` file can contain both enrollment audio and a speaker embedding.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

The base test suite runs without a GPU, audio devices, or downloaded weights. The optional Stream-TSE tests use PyTorch and safetensors, and the CUDA-specific test also needs a GPU.

The project source is MIT-licensed. See [LICENSE](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.md), and [training data attribution](docs/data-attribution.md).
