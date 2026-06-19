import json

import numpy as np

from rvi.activity import (
    ActivityFrame,
    TargetGateConfig,
    WindowActivityScore,
    apply_target_gate,
    frames_with_threshold,
    load_target_gate_config,
    save_target_gate_config,
    score_target_activity,
    suggest_threshold,
)
from rvi.segments import CaptureSegment, TARGET_SILENT, TARGET_SPEECH


class FakeScorer:
    def __init__(self, scores: list[float] | None = None) -> None:
        self.scores = list(scores or [])
        self.calls = 0

    def score(self, audio: np.ndarray, *, samplerate: int) -> WindowActivityScore:
        del samplerate
        self.calls += 1
        target_score = self.scores.pop(0) if self.scores else float(np.max(np.abs(audio)))
        return WindowActivityScore(
            rms_db=-20.0 if target_score else -80.0,
            energy_score=1.0 if target_score else 0.0,
            similarity=target_score,
            target_score=target_score,
            elapsed_ms=1.0,
        )

    def close(self) -> None:
        return None


def test_suggest_threshold_uses_labeled_positive_and_negative_windows() -> None:
    frames = [
        frame(TARGET_SILENT, 0.05),
        frame(TARGET_SILENT, 0.10),
        frame(TARGET_SPEECH, 0.70),
        frame(TARGET_SPEECH, 0.90),
    ]

    suggestion = suggest_threshold(frames)

    assert 0.10 < suggestion.threshold < 0.70
    assert suggestion.positive_windows == 2
    assert suggestion.negative_windows == 2
    assert suggestion.separation is not None
    assert suggestion.separation > 0


def test_score_target_activity_labels_frames_and_marks_activity() -> None:
    audio = np.ones((100, 1), dtype=np.float32) * 0.2
    segments = [
        CaptureSegment(TARGET_SILENT, 0.0, 0.05),
        CaptureSegment(TARGET_SPEECH, 0.05, 0.10),
    ]
    config = TargetGateConfig(threshold=0.5, window_ms=20, hop_ms=20)
    scorer = FakeScorer([0.1, 0.8, 0.8, 0.1, 0.1])

    frames = score_target_activity(
        audio,
        samplerate=1000,
        config=config,
        scorer=scorer,
        segments=segments,
    )

    assert scorer.calls == len(frames)
    assert any(activity.label == TARGET_SPEECH and activity.active for activity in frames)
    assert any(activity.label == TARGET_SILENT and not activity.active for activity in frames)


def test_apply_target_gate_suppresses_target_silent_and_preserves_speech() -> None:
    audio = np.ones((200, 1), dtype=np.float32) * 0.5
    config = TargetGateConfig(
        threshold=0.5,
        attack_ms=0,
        release_ms=0,
        hangover_ms=50,
        floor_db=-60,
    )
    frames = frames_with_threshold(
        [
            ActivityFrame(0.00, 0.05, -20, 1.0, 0.1, 0.1, False, TARGET_SILENT),
            ActivityFrame(0.05, 0.10, -20, 1.0, 0.8, 0.8, False, TARGET_SPEECH),
            ActivityFrame(0.10, 0.15, -20, 1.0, 0.1, 0.1, False, TARGET_SILENT),
            ActivityFrame(0.15, 0.20, -20, 1.0, 0.1, 0.1, False, TARGET_SILENT),
        ],
        threshold=0.5,
    )

    processed = apply_target_gate(audio, samplerate=1000, frames=frames, config=config)

    assert float(np.max(np.abs(processed[:50]))) < 0.01
    assert float(np.mean(np.abs(processed[50:100]))) > 0.45
    assert float(np.mean(np.abs(processed[100:150]))) > 0.45
    assert float(np.max(np.abs(processed[170:]))) < 0.01


def test_target_gate_config_roundtrip(tmp_path) -> None:
    path = tmp_path / "target_gate.json"
    config = TargetGateConfig(threshold=0.42, hangover_ms=123)

    save_target_gate_config(path, config, summary={"ok": True})
    loaded = load_target_gate_config(path)

    assert loaded.threshold == 0.42
    assert loaded.hangover_ms == 123
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["summary"] == {"ok": True}


def frame(label: str, score: float) -> ActivityFrame:
    return ActivityFrame(
        start_seconds=0.0,
        end_seconds=1.0,
        rms_db=-20.0,
        energy_score=1.0,
        similarity=score,
        target_score=score,
        active=False,
        label=label,
    )
