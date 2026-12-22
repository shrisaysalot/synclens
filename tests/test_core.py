import numpy as np
import pytest

from synclens.benchmark import synthetic_signals, run_benchmark
from synclens.core import estimate_offset, analyze_segments


@pytest.mark.parametrize("offset", [-240, -120, 0, 120, 240])
def test_known_offset(offset):
    _, mouth, audio = synthetic_signals(19, offset)
    result = estimate_offset(mouth, audio, 25)
    assert result.status == "estimated"
    assert abs(result.offset_ms - offset) <= 40


def test_silence_and_missing_faces():
    flat = np.zeros(200)
    missing = np.full(200, np.nan)
    assert estimate_offset(flat, flat, 25).offset_ms is None
    assert estimate_offset(missing, flat, 25).offset_ms is None


def test_independent_activity():
    rng = np.random.default_rng(17)
    assert estimate_offset(rng.random(400), rng.random(400), 25).status == "ambiguous"


def test_short_and_bad_input():
    assert estimate_offset([0, 1], [0, 1], 25).status == "insufficient_duration"
    with pytest.raises(ValueError):
        estimate_offset([0, 1], [0], 25)


def test_segments_detect_offset_change():
    _, first_mouth, first_audio = synthetic_signals(19, -160, seconds=8)
    _, second_mouth, second_audio = synthetic_signals(12, 160, seconds=8)
    report = analyze_segments(np.r_[first_mouth, second_mouth], np.r_[first_audio, second_audio], 25)
    assert report["segments"][0]["offset_ms"] == -160
    assert report["segments"][1]["offset_ms"] == 160


def test_benchmark():
    summary = run_benchmark()["summary"]
    assert summary["trials"] == 200
    assert summary["within_one_frame"] >= 180
