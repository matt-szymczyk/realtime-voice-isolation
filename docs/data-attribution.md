# Training Data Attribution

The reference Stream-TSE recipe uses:

- [LibriSpeech ASR corpus](https://www.openslr.org/12/), subsets `train-clean-100`, `dev-clean`, and `test-clean`, licensed under
  CC BY 4.0. LibriSpeech was prepared by Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur.
- [MUSAN](https://www.openslr.org/17/), licensed under CC BY 4.0. MUSAN was prepared by David Snyder, Guoguo Chen, and Daniel Povey.

RVI keeps official LibriSpeech train/dev/test speaker partitions separate. Enrollment is a different utterance from
the target speaker. Audio is mixed on demand and is not redistributed by this repository or by model packages.

An exported package records these sources in `manifest.json` and `MODEL_CARD.md`. Anyone training with additional
data must update both files and verify that the resulting weights can legally be released under the chosen terms.
