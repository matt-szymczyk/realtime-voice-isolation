from rvi.segments import (
    NOISE,
    TARGET_SILENT,
    TARGET_SPEECH,
    build_target_gate_script,
    default_segments_path,
    load_segments,
    segment_frame_bounds,
    segment_label_at,
    write_segments,
)


def test_target_gate_script_sequence_and_roundtrip(tmp_path) -> None:
    segments = build_target_gate_script(
        noise_seconds=1.0,
        speech_seconds=2.0,
        silent_seconds=3.0,
        repeats=2,
    )

    assert [segment.label for segment in segments] == [
        NOISE,
        TARGET_SPEECH,
        TARGET_SILENT,
        TARGET_SPEECH,
        TARGET_SILENT,
    ]
    assert segment_label_at(segments, 1.5) == TARGET_SPEECH
    assert segment_label_at(segments, 3.5) == TARGET_SILENT
    assert segment_frame_bounds(segments[1], samplerate=100, total_frames=1200) == (100, 300)

    path = tmp_path / "room.json"
    write_segments(path, segments, metadata={"samplerate": 100})
    loaded = load_segments(path)

    assert loaded == segments
    assert default_segments_path(tmp_path / "room.wav") == tmp_path / "room.json"
