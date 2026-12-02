# Stream-TSE Alpha

`stream-tse` is the low-latency path. It processes one 10 ms model frame at a time and keeps causal encoder, TCN, and
decoder state. There is no target-activity gate, multi-second chunk, or backend-owned inference queue.

## Prepare and train

From the repository root on Windows, set up the Python 3.12 CUDA environment:

~~~powershell
.\setup-windows.ps1 -Mode train
.\.venv\Scripts\Activate.ps1
~~~

Obtain the LibriSpeech and MUSAN datasets described in [Training Data Attribution](data-attribution.md) and place
them below a local `data` directory:

```text
data/
  LibriSpeech/train-clean-100/
  LibriSpeech/dev-clean/
  LibriSpeech/test-clean/
  musan/music/
  musan/noise/
  musan/speech/
```

Then run:

```powershell
rvi-train prepare --data-root data --device cuda:0
rvi-train train --config configs\stream_tse_v0.toml --data-root data --run-dir runs\stream-tse-v0
rvi-train evaluate --checkpoint runs\stream-tse-v0\best.pt --output-dir runs\stream-tse-v0\test
rvi-train export --checkpoint runs\stream-tse-v0\best.pt --metrics runs\stream-tse-v0\test\metrics.json --output-dir models\stream-tse-v0
```

`prepare` indexes audio and caches one fixed ECAPA vector per speaker. Mixtures and synthetic room responses are made
on demand, keeping disk use close to the source corpora rather than multiplying it with rendered mixtures.

Build the redistributable alpha archive after export:

```powershell
.\build-alpha.ps1 -Model models\stream-tse-v0
```

## Run locally

Use the exported model from the previous section. On a separate Windows machine, run `.\setup-windows.ps1`
in runtime mode and activate the virtual environment before running these commands. On first enrollment, SpeechBrain
downloads the ECAPA model. Replace the quoted device placeholders with names or indices from `rvi list-devices`.

~~~powershell
rvi list-devices
rvi enroll --input "<microphone>" --duration 20 --output profile.rvi --embedder ecapa --device cuda:0
rvi doctor-stream --model models\stream-tse-v0
rvi run --input "<microphone>" --output "<headphones>" --profile profile.rvi --backend stream-tse --model models\stream-tse-v0 --samplerate 48000 --blocksize 480 --queue-ms 100 --device cuda:0
rvi latency-probe --model models\stream-tse-v0
~~~

For creator applications, select VB-CABLE or a VoiceMeeter virtual input as `--output`, then choose the matching
virtual microphone in the application. Use headphones during setup to avoid acoustic feedback. These third-party
drivers are not bundled with RVI.

## Acceptance

Run the existing labeled benchmark against `gpu-cascade-target-gate` and `stream-tse`. The alpha target is at least
8 dB synthetic SI-SDR improvement, 35 dB target-absent attenuation, onset loss better than -3 dB, p95 model frame
processing below 10 ms, software end-to-end latency below 200 ms, and a 30-minute live run with zero drops or model
errors. Exported metrics are evidence, not a substitute for A/B listening.
