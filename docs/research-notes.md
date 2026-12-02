# Research Notes

## Stream-TSE alpha decision (June 2026)

RVI now has a clean-room causal Conv-TasNet/TCN implementation conditioned by fixed ECAPA embeddings. It borrows the
high-level causal target-speaker extraction pattern from SpeakerBeam-SS, Personalized PercepNet, VoiceFilter-Lite,
and DENSE without copying their code or weights. The implementation processes 10 ms frames, carries explicit causal
state, trains target-absent examples toward silence, and uses no external gate.

The first RTX 4090 runtime benchmark of the default 2.24M-parameter TCN measured eager p95 frame time of 6.82 ms and
RTF 0.544. Fixed-shape CUDA graph replay reduced this to p95 0.78 ms and RTF 0.058, so the planned S4D fallback is not
needed unless trained-model quality or later architecture growth changes the compute profile. MossFormer remains the
quality baseline until Stream-TSE weights pass the documented offline and live acceptance tests.

These notes track papers and implementation ideas for improving target-speaker isolation beyond the gain gate and GPU cascade prototypes.

## Current Problem

The current hybrid backend works best while the enrolled speaker is talking. When the target speaker is silent, residual TV or room speech can bleed through because the post-gate is loudness-based:

```text
current gate:
  loud enough -> open
  quiet enough -> attenuate
```

This is not the same as target-speaker activity detection:

```text
target-speaker gate:
  enrolled speaker active -> open smoothly
  enrolled speaker inactive -> suppress hard
```

The first experimental target-speaker activity gate is now implemented as `gpu-cascade-target-gate`. It uses sliding-window ECAPA similarity plus RMS energy as a rough PVAD-style score, then applies attack/release/hangover smoothing. This is not a trained PVAD model; it is a benchmarkable baseline that lets us collect labeled evidence before training or importing a stronger model.

## Papers

### Personal VAD: Speaker-Conditioned Voice Activity Detection

- URL: https://arxiv.org/abs/1908.04284
- Year: 2019
- Why it matters: introduces Personal VAD, a frame-level VAD conditioned on a target speaker embedding or speaker verification score.
- Useful idea: classify frames into non-speech, target-speaker speech, and non-target-speaker speech.
- Mapping to this repo: replace or augment the loudness-only post-gate in `gpu-cascade-gate` with a target-speaker-active probability.

### Personal VAD 2.0

- URL: https://arxiv.org/abs/2204.03793
- Year: 2022
- Why it matters: focuses on streaming/on-device PVAD with latency and resource constraints.
- Useful idea: a small streaming target-speaker VAD can run continuously and gate downstream ASR/audio.
- Mapping to this repo: use a lightweight streaming target gate after GPU separation, with hangover/release smoothing to avoid clipped syllables.

### Self-Supervised Pretraining for Robust Personalized VAD in Adverse Conditions

- URL: https://arxiv.org/abs/2312.16613
- Year: 2023
- Why it matters: studies self-supervised pretraining for PVAD robustness under noise.
- Useful idea: pretraining can improve target-speaker activity detection when the mixture has adverse noise.
- Mapping to this repo: if we train a PVAD model later, bootstrap from SSL representations rather than training only from supervised labels.

### Noise-Robust Target-Speaker Voice Activity Detection Through Self-Supervised Pretraining

- URL: https://arxiv.org/abs/2501.03184
- Year: 2025
- Why it matters: directly targets TS-VAD under noisy conditions using causal denoising APC pretraining.
- Useful idea: compare speaker-conditioning methods; FiLM conditioning is reported as strong.
- Mapping to this repo: a future `pvad-gate` backend could condition frame-level features on `profile_gpu_clean.rvi` using FiLM-like modulation.

### EEND-SAA: Enrollment-Less Main Speaker VAD

- URL: https://arxiv.org/abs/2509.11957
- Year: 2025
- Why it matters: streaming-compatible main-speaker VAD without enrollment.
- Useful idea: self-attention attractors can identify the main speaker when no explicit target profile exists.
- Mapping to this repo: lower priority than PVAD because this app already has enrollment, but useful if we add an enrollment-free mode.

### Adaptive Speaker Embedding Self-Augmentation for Personal VAD

- URL: https://arxiv.org/abs/2601.12769
- Year: 2026
- Why it matters: addresses short or imperfect enrollment by refining speaker embeddings from confident mixed-speech keyframes.
- Useful idea: start with enrollment embedding, collect high-confidence target frames during use, and adapt the embedding over time.
- Mapping to this repo: refine `profile_gpu_clean.rvi` during live use when ECAPA confidence is high, then use the updated embedding for target-speaker gating.

## Implementation Ideas

### Implemented Baseline

- `capture-script` records labeled `noise`, `target_speech`, and `target_silent` regions.
- `analyze-activity` scores sliding windows and writes `activity.csv`, `activity.json`, and `target_gate.json`.
- `gpu-cascade-target-gate` runs after `gpu-cascade` and suppresses output when the target-active score is below threshold.
- `bench --segments ...` reports target-silent attenuation, target-speech preservation, phrase onset loss, and hangover bleed.

### Near Term

- Improve or replace the current ECAPA-window scorer with a real `pvad-gate` or `target-vad-gate` stage after `gpu-cascade`.
- Inputs:
  - separated/enhanced audio chunk,
  - enrolled ECAPA embedding,
  - optional current candidate ECAPA score,
  - frame RMS and spectral features.
- Output:
  - target-speaker-active probability per frame or short window.
- Gate behavior:
  - open when target probability is high,
  - suppress hard when target probability is low,
  - use attack/release/hangover smoothing to avoid chopping words.

### Practical Baseline Before Training

- Compute ECAPA embeddings over short sliding windows of the processed output.
- Compare each window to the enrolled embedding.
- Combine similarity with regular speech VAD and RMS:

```text
open_score = vad_probability * speaker_similarity
```

- This will be rough but can be benchmarked before training a true PVAD model.

### Longer Term

- Train or import a small streaming PVAD model.
- Add adaptive embedding refinement from high-confidence target windows.
- Add benchmark labels or semi-automatic scoring:
  - noise-only bleed,
  - target speech preservation,
  - non-target speech suppression,
  - front-end clipping,
  - mid-speech clipping,
  - hangover bleed after speech.

## Current Backend Notes

- `gain-gate`: very effective during silence, but opens for TV whenever target speech is present.
- `gpu-cascade`: preserves target speech but does not suppress silence bleed enough on the current capture.
- `gpu-cascade-gate`: target separation plus loudness-based post-gate; currently a good practical fallback.
- `gpu-cascade-target-gate`: target separation plus speaker-aware post-gate; should reduce target-silent bleed, but depends on the quality of sliding-window ECAPA similarity.
