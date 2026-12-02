from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import tomllib
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from rvi.embedding import ECAPA_MODEL, EcapaEncoder
from rvi.stream_package import PACKAGE_FORMAT, PACKAGE_VERSION, sha256_file, write_checksums


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"rvi-train: error: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rvi-train", description="RVI Stream-TSE training tools")
    sub = parser.add_subparsers(required=True)
    prepare = sub.add_parser("prepare", help="index LibriSpeech/MUSAN and cache ECAPA speaker vectors")
    prepare.add_argument("--data-root", required=True)
    prepare.add_argument("--device", default="cuda:0")
    prepare.add_argument("--skip-embeddings", action="store_true")
    prepare.set_defaults(func=cmd_prepare)

    train = sub.add_parser("train", help="train a causal Stream-TSE model")
    train.add_argument("--config", required=True)
    train.add_argument("--data-root", required=True)
    train.add_argument("--run-dir", required=True)
    train.add_argument("--resume")
    train.set_defaults(func=cmd_train)

    evaluate = sub.add_parser("evaluate", help="evaluate a checkpoint on the test manifest")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--data-root")
    evaluate.add_argument("--output-dir", required=True)
    evaluate.add_argument("--device", default="cuda:0")
    evaluate.set_defaults(func=cmd_evaluate)

    export = sub.add_parser("export", help="export a verified MIT safetensors package")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output-dir", required=True)
    export.add_argument("--metrics")
    export.set_defaults(func=cmd_export)
    return parser


def cmd_prepare(args: argparse.Namespace) -> int:
    root = Path(args.data_root)
    manifests = root / "rvi-manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    splits = {"train": "train-clean-100", "dev": "dev-clean", "test": "test-clean"}
    indexed: dict[str, list[dict[str, str]]] = {}
    for name, folder in splits.items():
        source = root / "LibriSpeech" / folder
        files = sorted(source.rglob("*.flac"))
        if not files:
            raise FileNotFoundError(
                f"No FLAC files found in {source}. Download LibriSpeech {folder} from OpenSLR 12 first."
            )
        records = [
            {"path": str(path.resolve()), "speaker": path.stem.split("-")[0], "split": name}
            for path in files
        ]
        _write_jsonl(manifests / f"librispeech-{name}.jsonl", records)
        indexed[name] = records
    musan_root = root / "musan"
    noise = [
        {"path": str(path.resolve()), "kind": path.relative_to(musan_root).parts[0]}
        for path in sorted(musan_root.rglob("*.wav"))
    ]
    if not noise:
        raise FileNotFoundError(f"No MUSAN WAV files found in {musan_root}. Download OpenSLR 17 first.")
    _write_jsonl(manifests / "musan.jsonl", noise)
    if not args.skip_embeddings:
        _cache_embeddings(indexed["train"], manifests / "ecapa-train.json", device=args.device)
        _cache_embeddings(indexed["dev"], manifests / "ecapa-dev.json", device=args.device)
        _cache_embeddings(indexed["test"], manifests / "ecapa-test.json", device=args.device)
    summary = {"splits": {key: len(value) for key, value in indexed.items()}, "musan": len(noise)}
    (manifests / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    torch = _torch()
    from torch.utils.data import DataLoader
    from rvi.stream_model import StreamTseConfig, StreamTseModel

    config_payload = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    model_config = StreamTseConfig.from_dict(config_payload.get("model", {}))
    training = config_payload.get("training", {})
    seed = int(training.get("seed", 1337))
    _set_seed(seed, torch)
    device = str(training.get("device", "cuda:0" if torch.cuda.is_available() else "cpu"))
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, run_dir / "config.toml")
    dataset = MixtureDataset(
        Path(args.data_root),
        split="train",
        sequence_seconds=float(training.get("sequence_seconds", 4.0)),
        samples_per_epoch=int(training.get("samples_per_epoch", 10_000)),
        seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(training.get("batch_size", 16)),
        shuffle=False,
        num_workers=int(training.get("workers", 4)),
        pin_memory=device.startswith("cuda"),
    )
    model = StreamTseModel(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training.get("learning_rate", 3e-4)))
    epochs = int(training.get("epochs", 100))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    start_epoch = 0
    best_score = -math.inf
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint.get("best_score", -math.inf))
    accumulation = int(training.get("accumulation_steps", 2))
    patience = int(training.get("early_stopping_patience", 10))
    stale = 0
    for epoch in range(start_epoch, epochs):
        dataset.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        for step, batch in enumerate(loader):
            mixture, target, embedding, present = [value.to(device) for value in batch]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                estimate, activity = model(mixture, embedding)
                loss, _ = stream_tse_loss(estimate, target, activity, present)
                loss = loss / accumulation
            scaler.scale(loss).backward()
            if (step + 1) % accumulation == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(training.get("gradient_clip", 5.0)))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            running += float(loss.detach()) * accumulation
        if len(loader) % accumulation:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(training.get("gradient_clip", 5.0)))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        validation = evaluate_model(model, Path(args.data_root), split="dev", device=device, samples=64)
        score = validation["si_sdri_db"] + 0.1 * validation["absent_attenuation_db"]
        checkpoint = {
            "epoch": epoch,
            "model_config": model_config.to_dict(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_score": max(best_score, score),
            "validation": validation,
            "data_root": str(Path(args.data_root).resolve()),
            "seed": seed,
        }
        torch.save(checkpoint, run_dir / "last.pt")
        if score > best_score:
            best_score = score
            stale = 0
            torch.save(checkpoint, run_dir / "best.pt")
        else:
            stale += 1
        print(f"epoch={epoch} loss={running / max(len(loader), 1):.4f} score={score:.3f} {validation}")
        if stale >= patience:
            break
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    torch = _torch()
    from rvi.stream_model import StreamTseConfig, StreamTseModel

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model = StreamTseModel(StreamTseConfig.from_dict(checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    data_root = Path(args.data_root or checkpoint["data_root"])
    metrics = evaluate_model(model.to(args.device), data_root, split="test", device=args.device, samples=256)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    torch = _torch()
    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise RuntimeError("Export requires safetensors. Install `.[train]`.") from exc
    from rvi.stream_model import StreamTseConfig, StreamTseModel

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = StreamTseConfig.from_dict(checkpoint["model_config"])
    model = StreamTseModel(config)
    model.load_state_dict(checkpoint["model"])
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    weights = {key: value.detach().contiguous().cpu() for key, value in model.state_dict().items()}
    save_file(weights, str(output / "model.safetensors"))
    metrics = checkpoint.get("validation", {})
    if args.metrics:
        metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    manifest = {
        "format": PACKAGE_FORMAT,
        "format_version": PACKAGE_VERSION,
        "architecture": "causal-conv-tasnet-tcn",
        "model_config": config.to_dict(),
        "sample_rate": config.sample_rate,
        "frame_size": config.frame_size,
        "algorithmic_delay_samples": model.algorithmic_delay_samples,
        "embedding_model": ECAPA_MODEL,
        "embedding_dimensions": config.embedding_dim,
        "license": "MIT",
        "training_data": [
            {"name": "LibriSpeech", "subset": "train-clean-100", "license": "CC BY 4.0"},
            {"name": "MUSAN", "license": "CC BY 4.0"},
        ],
        "metrics": {key: float(value) for key, value in metrics.items()},
        "artifacts": {"model.safetensors": sha256_file(output / "model.safetensors")},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    license_source = Path(__file__).resolve().parents[2] / "LICENSE"
    shutil.copy2(license_source, output / "LICENSE")
    (output / "MODEL_CARD.md").write_text(_model_card(manifest), encoding="utf-8")
    write_checksums(output, ["manifest.json", "model.safetensors", "MODEL_CARD.md", "LICENSE"])
    print(f"Exported Stream-TSE package: {output}")
    return 0


class MixtureDataset:
    def __init__(self, data_root: Path, *, split: str, sequence_seconds: float, samples_per_epoch: int, seed: int):
        self.root = data_root / "rvi-manifests"
        self.records = _read_jsonl(self.root / f"librispeech-{split}.jsonl")
        self.noise = _read_jsonl(self.root / "musan.jsonl")
        self.embeddings = json.loads((self.root / f"ecapa-{split}.json").read_text(encoding="utf-8"))
        self.by_speaker: dict[str, list[dict[str, str]]] = {}
        for record in self.records:
            self.by_speaker.setdefault(record["speaker"], []).append(record)
        self.speakers = sorted(self.by_speaker)
        self.frames = int(round(sequence_seconds * 16_000))
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, index: int):
        torch = _torch()
        rng = random.Random(self.seed + self.epoch * self.samples_per_epoch + index)
        target_speaker = rng.choice(self.speakers)
        enrollment_source = self.embeddings[target_speaker].get("source")
        target_candidates = [
            record for record in self.by_speaker[target_speaker] if record["path"] != enrollment_source
        ] or self.by_speaker[target_speaker]
        target_record = rng.choice(target_candidates)
        scenario = rng.random()
        target_present = scenario < 0.75
        interferer_present = scenario < 0.45 or 0.75 <= scenario < 0.95
        noise_present = scenario < 0.65 or scenario >= 0.75
        target = _load_crop(target_record["path"], self.frames, rng) if target_present else np.zeros(self.frames, np.float32)
        if target_present and 0.65 <= scenario < 0.75:
            target = _apply_rir(target, rng)
        mixture = target.copy()
        if interferer_present:
            choices = [speaker for speaker in self.speakers if speaker != target_speaker]
            interferer = _load_crop(rng.choice(self.by_speaker[rng.choice(choices)])["path"], self.frames, rng)
            mixture += _at_snr(interferer, target if target_present else interferer, rng.uniform(-8.0, 8.0))
        if noise_present:
            noise = _load_crop(rng.choice(self.noise)["path"], self.frames, rng)
            reference = target if target_present else mixture
            if float(np.sqrt(np.mean(reference**2))) < 1e-6:
                reference = noise
            mixture += _at_snr(noise, reference, rng.uniform(-10.0, 25.0))
        gain = 10 ** (rng.uniform(-6.0, 3.0) / 20.0)
        mixture = mixture * gain
        peak = float(np.max(np.abs(mixture))) if mixture.size else 0.0
        peak_scale = min(1.0, 0.95 / max(peak, 1e-8))
        mixture = (mixture * peak_scale).astype(np.float32)
        target = target * gain * peak_scale
        embedding = np.asarray(self.embeddings[target_speaker]["vector"], dtype=np.float32)
        return (
            torch.from_numpy(mixture),
            torch.from_numpy(target.astype(np.float32)),
            torch.from_numpy(embedding),
            torch.tensor(float(target_present), dtype=torch.float32),
        )


def stream_tse_loss(estimate, target, activity, present):
    torch = _torch()
    present_mask = present > 0.5
    l1 = torch.mean(torch.abs(estimate - target))
    absent_energy = torch.mean(estimate[~present_mask] ** 2) if torch.any(~present_mask) else estimate.new_tensor(0.0)
    sisdr = -si_sdr(estimate[present_mask], target[present_mask]).mean() if torch.any(present_mask) else estimate.new_tensor(0.0)
    stft = multi_resolution_stft_loss(estimate[present_mask], target[present_mask]) if torch.any(present_mask) else estimate.new_tensor(0.0)
    activity_target = present.unsqueeze(1).expand_as(activity)
    activity_loss = torch.nn.functional.binary_cross_entropy(activity, activity_target)
    total = sisdr + 0.5 * stft + 0.2 * l1 + 5.0 * absent_energy + 0.1 * activity_loss
    return total, {"si_sdr": sisdr, "stft": stft, "l1": l1, "absent": absent_energy, "activity": activity_loss}


def si_sdr(estimate, target):
    torch = _torch()
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    scale = torch.sum(estimate * target, dim=-1, keepdim=True) / (torch.sum(target**2, dim=-1, keepdim=True) + 1e-8)
    projection = scale * target
    noise = estimate - projection
    return 10.0 * torch.log10((torch.sum(projection**2, dim=-1) + 1e-8) / (torch.sum(noise**2, dim=-1) + 1e-8))


def multi_resolution_stft_loss(estimate, target):
    torch = _torch()
    losses = []
    candidates = [fft for fft in (256, 512, 1024) if fft <= estimate.shape[-1]]
    if not candidates:
        candidates = [2 ** int(math.floor(math.log2(max(estimate.shape[-1], 2))))]
    for fft in candidates:
        window = torch.hann_window(fft, device=estimate.device)
        left = torch.stft(
            estimate, fft, hop_length=max(1, fft // 4), window=window, center=False, return_complex=True
        ).abs()
        right = torch.stft(
            target, fft, hop_length=max(1, fft // 4), window=window, center=False, return_complex=True
        ).abs()
        losses.append(torch.mean(torch.abs(torch.log1p(left) - torch.log1p(right))))
    return sum(losses) / len(losses)


def evaluate_model(model, data_root: Path, *, split: str, device: str, samples: int) -> dict[str, float]:
    torch = _torch()
    dataset = MixtureDataset(data_root, split=split, sequence_seconds=4.0, samples_per_epoch=samples, seed=2026)
    present_scores, input_scores, absent, onset_delta = [], [], [], []
    clipped_samples = 0
    model.eval()
    with torch.inference_mode():
        for index in range(samples):
            mixture, target, embedding, present = dataset[index]
            estimate, _ = model(mixture.unsqueeze(0).to(device), embedding.unsqueeze(0).to(device))
            clipped_samples += int(torch.count_nonzero(torch.abs(estimate) >= 0.999).item())
            if present.item() > 0.5:
                present_scores.append(float(si_sdr(estimate, target.unsqueeze(0).to(device)).item()))
                input_scores.append(float(si_sdr(mixture.unsqueeze(0).to(device), target.unsqueeze(0).to(device)).item()))
                onset = min(8_000, target.numel())
                output_rms = torch.sqrt(torch.mean(estimate[..., :onset] ** 2) + 1e-12)
                target_rms = torch.sqrt(torch.mean(target[:onset].to(device) ** 2) + 1e-12)
                onset_delta.append(float((20 * torch.log10(output_rms / target_rms)).item()))
            else:
                ratio = torch.sqrt(torch.mean(mixture.to(device) ** 2) + 1e-12) / torch.sqrt(torch.mean(estimate**2) + 1e-12)
                absent.append(float(20 * torch.log10(ratio).item()))
    metrics = {
        "si_sdri_db": float(np.mean(present_scores) - np.mean(input_scores)) if present_scores else 0.0,
        "absent_attenuation_db": float(np.mean(absent)) if absent else 0.0,
        "phrase_onset_rms_delta_db": float(np.mean(onset_delta)) if onset_delta else -120.0,
        "clipped_samples": float(clipped_samples),
    }
    metrics["acceptance_pass"] = float(
        metrics["si_sdri_db"] >= 8.0
        and metrics["absent_attenuation_db"] >= 35.0
        and metrics["phrase_onset_rms_delta_db"] > -3.0
        and clipped_samples == 0
    )
    return metrics


def _cache_embeddings(records: list[dict[str, str]], output: Path, *, device: str) -> None:
    by_speaker: dict[str, list[dict[str, str]]] = {}
    for record in records:
        by_speaker.setdefault(record["speaker"], []).append(record)
    encoder = EcapaEncoder(device=device)
    payload = {}
    for index, (speaker, utterances) in enumerate(sorted(by_speaker.items()), 1):
        audio = _load_crop(utterances[0]["path"], 16_000 * 8, random.Random(0))
        vector = encoder.encode(audio, samplerate=16_000).reshape(-1)
        payload[speaker] = {
            "model": ECAPA_MODEL,
            "dimensions": len(vector),
            "vector": vector.tolist(),
            "source": utterances[0]["path"],
        }
        print(f"embedding {index}/{len(by_speaker)} speaker={speaker}", flush=True)
    output.write_text(json.dumps(payload), encoding="utf-8")


def _load_crop(path: str, frames: int, rng: random.Random) -> np.ndarray:
    try:
        import torchaudio
    except ImportError as exc:
        raise RuntimeError("Training data loading requires torchaudio. Install `.[train]`.") from exc
    audio, sample_rate = torchaudio.load(path)
    mono = audio.mean(dim=0)
    if sample_rate != 16_000:
        mono = torchaudio.functional.resample(mono, sample_rate, 16_000)
    values = mono.numpy().astype(np.float32)
    if values.size < frames:
        repeats = math.ceil(frames / max(values.size, 1))
        values = np.tile(values, repeats)
    start = rng.randrange(0, max(values.size - frames + 1, 1))
    return values[start : start + frames].copy()


def _at_snr(audio: np.ndarray, reference: np.ndarray, snr_db: float) -> np.ndarray:
    audio_rms = max(float(np.sqrt(np.mean(audio**2))), 1e-8)
    ref_rms = max(float(np.sqrt(np.mean(reference**2))), 1e-8)
    return audio * (ref_rms / audio_rms) * 10 ** (-snr_db / 20.0)


def _apply_rir(audio: np.ndarray, rng: random.Random) -> np.ndarray:
    rt60 = rng.uniform(0.15, 0.8)
    length = min(len(audio), int(16_000 * rt60))
    rir = np.zeros(length, dtype=np.float32)
    rir[0] = 1.0
    for _ in range(rng.randint(3, 10)):
        delay = rng.randrange(80, max(81, length))
        rir[delay] += rng.uniform(-0.4, 0.4) * math.exp(-3.0 * delay / max(length, 1))
    return np.convolve(audio, rir, mode="full")[: len(audio)].astype(np.float32)


def _set_seed(seed: int, torch: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _read_jsonl(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, records: list[dict[str, str]]) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Training requires Torch. Install `.[train]`.") from exc
    return torch


def _model_card(manifest: dict[str, Any]) -> str:
    return f"""# RVI Stream-TSE Model Card

This is an experimental causal target-speaker extraction model for local audio processing.

## Architecture

`{manifest['architecture']}` at 16 kHz with {manifest['frame_size']} sample frames. The model is conditioned on
{manifest['embedding_model']} speaker embeddings and has a declared algorithmic delay of
{manifest['algorithmic_delay_samples']} model samples.

## Training Data

- LibriSpeech train-clean-100 (CC BY 4.0)
- MUSAN (CC BY 4.0)

Synthetic mixtures include target-present, target-absent, competing-speaker, music/noise, and reverberant cases.

## Limitations

This alpha model is not suitable for surveillance, biometric identification, safety-critical communications, or
decisions about people. Quality varies with room acoustics, microphones, languages, and voices outside training data.

## License

MIT. Dataset licenses and attribution remain separate and are recorded above.
"""
