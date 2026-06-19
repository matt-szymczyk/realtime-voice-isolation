from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


SEGMENTS_FORMAT = "rvi.capture-segments"
SEGMENTS_VERSION = 1

NOISE = "noise"
TARGET_SPEECH = "target_speech"
TARGET_SILENT = "target_silent"


@dataclass(frozen=True, slots=True)
class CaptureSegment:
    label: str
    start_seconds: float
    end_seconds: float
    cue: str = ""

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


def build_target_gate_script(
    *,
    noise_seconds: float = 5.0,
    speech_seconds: float = 5.0,
    silent_seconds: float = 5.0,
    repeats: int = 2,
) -> list[CaptureSegment]:
    if noise_seconds < 0:
        raise ValueError("noise_seconds must be zero or greater.")
    if speech_seconds <= 0:
        raise ValueError("speech_seconds must be greater than zero.")
    if silent_seconds <= 0:
        raise ValueError("silent_seconds must be greater than zero.")
    if repeats <= 0:
        raise ValueError("repeats must be greater than zero.")

    segments: list[CaptureSegment] = []
    cursor = 0.0
    if noise_seconds > 0:
        segments.append(
            CaptureSegment(
                label=NOISE,
                start_seconds=cursor,
                end_seconds=cursor + noise_seconds,
                cue="NOISE ONLY. Keep TV/music/room speakers on and do not talk.",
            )
        )
        cursor += noise_seconds

    for index in range(repeats):
        segments.append(
            CaptureSegment(
                label=TARGET_SPEECH,
                start_seconds=cursor,
                end_seconds=cursor + speech_seconds,
                cue=f"SPEAK PHRASE {index + 1}. Keep the room noise unchanged.",
            )
        )
        cursor += speech_seconds
        segments.append(
            CaptureSegment(
                label=TARGET_SILENT,
                start_seconds=cursor,
                end_seconds=cursor + silent_seconds,
                cue=f"SILENT WITH TV/ROOM NOISE {index + 1}. Do not talk.",
            )
        )
        cursor += silent_seconds
    return segments


def script_duration_seconds(segments: Iterable[CaptureSegment]) -> float:
    return max((segment.end_seconds for segment in segments), default=0.0)


def segment_at(segments: Iterable[CaptureSegment], elapsed_seconds: float) -> CaptureSegment | None:
    last_segment: CaptureSegment | None = None
    for segment in segments:
        last_segment = segment
        if segment.start_seconds <= elapsed_seconds < segment.end_seconds:
            return segment
    return last_segment if last_segment is not None and elapsed_seconds >= last_segment.end_seconds else None


def segment_label_at(segments: Iterable[CaptureSegment], elapsed_seconds: float) -> str:
    segment = segment_at(segments, elapsed_seconds)
    return segment.label if segment is not None else "recording"


def segment_frame_bounds(
    segment: CaptureSegment,
    *,
    samplerate: int,
    total_frames: int,
) -> tuple[int, int]:
    if samplerate <= 0:
        raise ValueError("samplerate must be greater than zero.")
    start = min(total_frames, max(0, int(round(segment.start_seconds * samplerate))))
    end = min(total_frames, max(start, int(round(segment.end_seconds * samplerate))))
    return start, end


def default_segments_path(output_wav: str | Path) -> Path:
    path = Path(output_wav)
    return path.with_suffix(".json")


def write_segments(
    path: str | Path,
    segments: list[CaptureSegment],
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    payload = {
        "format": SEGMENTS_FORMAT,
        "version": SEGMENTS_VERSION,
        "duration_seconds": script_duration_seconds(segments),
        "segments": [asdict(segment) for segment in segments],
        "metadata": metadata or {},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_segments(path: str | Path) -> list[CaptureSegment]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != SEGMENTS_FORMAT:
        raise ValueError(f"{path} is not an RVI capture segment file.")
    version = int(payload.get("version", 0))
    if version != SEGMENTS_VERSION:
        raise ValueError(f"Unsupported capture segment version {version}.")
    return [CaptureSegment(**segment) for segment in payload.get("segments", [])]
