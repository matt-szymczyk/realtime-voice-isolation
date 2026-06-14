from rvi.recording import capture_phase


def test_capture_phase_marks_noise_then_voice() -> None:
    assert capture_phase(0.0, 5.0) == "noise"
    assert capture_phase(4.9, 5.0) == "noise"
    assert capture_phase(5.0, 5.0) == "voice"


def test_capture_phase_without_noise_window_is_recording() -> None:
    assert capture_phase(1.0, None) == "recording"
