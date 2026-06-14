# realtime-voice-isolation

Minimal real-time audio processing prototype for Python 3.12.

v1 focuses on a stable local audio pipeline:

- list PortAudio devices,
- record a short local voice enrollment profile,
- read live microphone audio,
- process audio in a worker thread with a pluggable backend,
- play the processed audio through a selected output device,
- print runtime stats for latency, underruns, overruns, and dropped frames.

The audio callback only moves audio blocks between PortAudio and queues. Backend processing runs outside the callback.

## Install

Use Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"
```

On macOS/Linux, activate with the usual shell-specific venv command.

## Commands

List devices:

```bash
rvi list-devices
```

Record a local voice profile:

```bash
rvi enroll --duration 20 --output profile.rvi
```

Run real-time passthrough:

```bash
rvi run --input "<mic>" --output "<speakers/headphones>" --profile profile.rvi --backend passthrough
```

Run with a simple gain and noise gate backend:

```bash
rvi run --input "<mic>" --output "<speakers/headphones>" --profile profile.rvi --backend gain-gate
```

Record a repeatable room/noise benchmark capture:

```bash
rvi capture --input "<mic>" --duration 30 --noise-seconds 5 --output captures/room.wav
```

During capture the CLI prints the noise-only phase and a `START TALKING NOW` cue when the noise window has passed.

Process a capture through one backend:

```bash
rvi process-file --input captures/room.wav --output out.wav --profile profile.rvi --backend gain-gate
```

Benchmark several backends and write A/B WAV files plus `report.json`:

```bash
rvi bench --input captures/room.wav --profile profile.rvi --backends passthrough,gain-gate,gpu-cascade --output-dir bench/run1
```

List available backends:

```bash
rvi backends
```

Check optional GPU backend setup:

```bash
rvi doctor-gpu
```

Validate device settings without opening a live stream:

```bash
rvi check-settings --input "<mic>" --output "<speakers/headphones>"
```

Device selectors accept either a device index or a case-insensitive substring of the device name.

## Useful run options

```bash
rvi run \
  --input "<mic>" \
  --output "<headphones>" \
  --backend gain-gate \
  --duration 300 \
  --gain-db 3 \
  --gate-threshold-db -45 \
  --samplerate 48000 \
  --blocksize 480 \
  --input-channels 1 \
  --output-channels 2
```

The CLI defaults to 44100 Hz with 480-frame blocks. Lower block sizes reduce latency but increase glitch risk. If the stream underruns or overruns, try a larger `--blocksize` or use `--latency high`. Use `--samplerate 48000` for devices that advertise stable 48 kHz support.

The experimental `gpu-cascade` backend intentionally uses much larger chunks:

```bash
rvi run \
  --input "<mic>" \
  --output "<headphones>" \
  --profile profile.rvi \
  --backend gpu-cascade \
  --latency high \
  --queue-ms 8000 \
  --chunk-ms 3000 \
  --overlap-ms 500 \
  --device cuda:0
```

It queues multi-second chunks to a backend-owned model worker. The PortAudio callback still only moves buffers.

## GPU setup

The default install stays lightweight. Experimental GPU support is optional:

```bash
python -m pip install -e ".[gpu]"
```

If your environment resolves a CPU-only Torch build, install a CUDA-enabled Torch/Torchaudio pair for your NVIDIA driver first, then reinstall the project. Use `rvi doctor-gpu` to confirm Torch, CUDA, ClearVoice, and SpeechBrain are visible in the active environment.

For an RTX 4090 on a CUDA 12.8 compatible driver, the CUDA wheel command is:

```bash
python -m pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
python -m pip install --force-reinstall "numpy>=1.26,<2"
```

Create a GPU-ready target profile with an ECAPA embedding:

```bash
rvi enroll --input "<mic>" --duration 20 --output profile_gpu.rvi --embedder ecapa --device cuda:0
```

For quick bootstrapping from an existing WAV segment:

```bash
rvi profile-from-wav --input captures/room.wav --start 5 --duration 20 --output profile_gpu.rvi --embedder ecapa --device cuda:0
```

## Local validation

After choosing device indexes from `rvi list-devices`, validate settings first:

```bash
rvi check-settings --input 1 --output 8 --samplerate 44100
```

Then record a short profile and run a bounded stability pass:

```bash
rvi enroll --input 1 --duration 20 --output profile.rvi
rvi run --input 1 --output 8 --profile profile.rvi --backend passthrough --duration 300 --report-interval 5
rvi run --input 1 --output 8 --profile profile.rvi --backend gain-gate --duration 300 --report-interval 5
```

Use headphones or low speaker volume during live passthrough to avoid feedback.

## v1 backends

- `passthrough`: forwards audio unchanged.
- `gain-gate`: applies gain and a simple RMS gate in the worker thread.
- `target-speaker`: experimental placeholder for future target-speaker isolation. It loads the local profile metadata and performs conservative profile-aware level control, but it is not an AI isolation model yet.
- `gpu-cascade`: experimental high-latency backend for RTX-class testing. It uses ClearVoice/MossFormer speech separation and ECAPA speaker similarity when the optional GPU stack and a v2 profile are available. If the optional stack is missing, it fails clearly instead of silently falling back.
- `gpu-cascade-gate`: runs `gpu-cascade` first, then applies the configured gain gate to suppress residual room noise between phrases.

## Benchmarking

Personal listening is still the final judge, but use `rvi bench` before comparing model changes. The default capture protocol assumes the first 5 seconds contain only the TV/music/room noise, followed by your voice over that same noise. The benchmark report includes real-time factor, noise-only attenuation, speech segment RMS change, clipping, backend model timing, and per-backend errors.

Profiles saved by `rvi enroll` now use v2 and include a compact 16 kHz mono enrollment waveform. Existing v1 profiles still load, but `gpu-cascade` requires a v2 profile. To add an ECAPA embedding during enrollment:

```bash
rvi enroll --duration 20 --output profile.rvi --embedder ecapa --device cuda:0
```

Run the full GPU benchmark:

```bash
rvi bench --input captures/room.wav --profile profile_gpu.rvi --backends passthrough,gain-gate,gpu-cascade --output-dir bench/room_gpu --noise-seconds 5 --chunk-ms 3000 --overlap-ms 500 --device cuda:0
```

Run the hybrid GPU plus gate backend:

```bash
rvi bench --input captures/room.wav --profile profile_gpu.rvi --backends passthrough,gain-gate,gpu-cascade,gpu-cascade-gate --output-dir bench/room_gpu_hybrid --noise-seconds 5 --gate-threshold-db -38 --chunk-ms 3000 --overlap-ms 500 --device cuda:0
```

If the post-enhanced output sounds metallic, rerun with:

```bash
rvi bench --input captures/room.wav --profile profile_gpu.rvi --backends gpu-cascade --output-dir bench/room_gpu_no_enhance --noise-seconds 5 --gpu-no-post-enhance --device cuda:0
```

## Tests

```bash
pytest
```
