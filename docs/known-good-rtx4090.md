# Known-Good RTX 4090 Result

Recorded on 2026-06-19 with an RTX 4090. This recipe produced the first subjectively excellent target-speaker isolation result in the test room with TV/music and other speakers present.

## Prerequisites

- Python 3.12 environment with the GPU dependencies installed.
- CUDA-enabled Torch detected by `rvi doctor-gpu`.
- A clean target-only profile with an ECAPA embedding: `profile_gpu_clean.rvi`.
- Keep TV/music/room-speaker volume stable throughout capture and testing.

## Reproduction

Enroll a clean profile using only the target speaker's voice, then record the labeled room capture. Follow the CLI cues exactly: stay silent in `noise` and `target_silent` sections, and speak naturally in `target_speech` sections.

```powershell
rvi enroll --input "<microphone>" --duration 20 --output profile_gpu_clean.rvi --embedder ecapa --device cuda:0
rvi capture-script --input "<microphone>" --output captures\target_gate_room.wav
```

Analyze the separated output and generate the target gate configuration:

```powershell
rvi analyze-activity --input captures\target_gate_room.wav --segments captures\target_gate_room.json --profile profile_gpu_clean.rvi --backend gpu-cascade --output-dir bench\activity --chunk-ms 3000 --overlap-ms 500 --device cuda:0
```

The successful run generated `bench\activity\target_gate.json` with:

```text
threshold       0.2886094056
window_ms       1000
hop_ms          250
attack_ms       20
release_ms      350
hangover_ms     300
floor_db        -70
energy_floor_db -60
lookahead_ms    0
```

Run the live backend:

```powershell
rvi run --input "<microphone>" --output "<headphones>" --profile profile_gpu_clean.rvi --backend gpu-cascade-target-gate --target-gate-config bench\activity\target_gate.json --samplerate 48000 --latency high --queue-ms 10000 --chunk-ms 3000 --overlap-ms 500 --device cuda:0
```

## Observed Runtime

- No input/output queue drops or dropped frames.
- No GPU backend errors.
- Initial output underruns: 3-5 while the multi-second pipeline fills.
- First GPU chunk: about 1151ms; later average settled near 708-810ms.
- ECAPA target scoring averaged roughly 2-3ms once audio reached the gate.
- The live target threshold was `0.289`.
- Example target score while speaking: `0.395`, above threshold.
- Example target score while silent/non-target audio remained: `0.125`, below threshold.

## Why It Works

`gpu-cascade` first separates speech and selects the stream closest to the enrolled ECAPA embedding. The target activity gate then scores 1-second windows against the same enrolled identity. Audio passes only when the score exceeds the calibrated threshold; otherwise it is reduced to the configured floor. Attack, release, and hangover smoothing prevent obvious syllable chopping.

The clean target-only enrollment and labeled room calibration are both important. Reusing another room, microphone position, or substantially different noise level may require running `capture-script` and `analyze-activity` again.

## Next Work

Quality is good, but end-to-end perceived latency remains high because the pipeline uses 3000ms model chunks, 500ms overlap, and a 1000ms activity window. Preserve this configuration as the quality baseline while reducing latency incrementally and comparing against the labeled benchmark.
