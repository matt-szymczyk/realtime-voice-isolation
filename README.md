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

List available backends:

```bash
rvi backends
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

## Tests

```bash
pytest
```
