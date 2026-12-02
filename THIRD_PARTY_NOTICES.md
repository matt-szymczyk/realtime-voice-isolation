# Third-Party Notices

RVI source code is released under the [MIT License](LICENSE). The source distribution contains code and a
training recipe. The dependencies, pretrained embedding model, and training datasets listed below are obtained
separately under their own terms.

| Component | Purpose | License |
| --- | --- | --- |
| NumPy | Audio arrays and DSP | BSD-3-Clause |
| python-sounddevice | PortAudio bindings | MIT |
| PyTorch / torchaudio | Model runtime and training | BSD-3-Clause |
| safetensors | Non-pickle weight format | Apache-2.0 |
| SpeechBrain | ECAPA speaker embeddings | Apache-2.0 |
| `speechbrain/spkrec-ecapa-voxceleb` | Fixed embedding weights | Apache-2.0 model card |
| ClearerVoice-Studio / ClearVoice models | Optional legacy cascade baseline | Apache-2.0 |
| LibriSpeech train-clean-100/dev-clean/test-clean | Stream-TSE speech training/evaluation | CC BY 4.0 |
| MUSAN | Training noise, music, and speech | CC BY 4.0 |

The optional legacy ClearVoice backend is not part of exported Stream-TSE model packages. Run-time and model SBOMs
are in `sbom/`. Before commercial distribution, regenerate the SBOM from the exact locked environment and retain all
upstream notices.
