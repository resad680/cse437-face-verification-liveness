"""Tests for the demo feedback features: generated sound cues, the
face_detected cooldown, and frame annotation (src/feedback.py, src/visualize.py)."""
from __future__ import annotations

import wave

import numpy as np
import pytest

from src.feedback import CUES, SoundCooldown, cue_for_status, get_cue_path
from src.visualize import STATUS_COLORS_BGR, annotate_frame, draw_face_guide_oval


# ----------------------------------------------------------------- sound cues
@pytest.mark.parametrize("cue", CUES)
def test_cue_wav_generated_and_valid(tmp_path, cue):
    path = get_cue_path(cue, tmp_path, volume=0.5)
    assert path.exists() and path.stat().st_size > 100
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() > 0
        duration = wf.getnframes() / wf.getframerate()
    assert duration >= 0.1  # non-trivial length
    # Cached on second call (same path, still exists).
    assert get_cue_path(cue, tmp_path, volume=0.5) == path


def test_cues_differ_from_each_other(tmp_path):
    paths = {cue: get_cue_path(cue, tmp_path, volume=0.5) for cue in CUES}
    blobs = {cue: p.read_bytes() for cue, p in paths.items()}
    assert len(set(blobs.values())) == len(CUES)


def test_cue_for_status_mapping():
    assert cue_for_status("verified") == "success"
    assert cue_for_status("spoof_rejected") == "spoof"
    assert cue_for_status("unknown_rejected") == "unknown"
    assert cue_for_status("no_face") == "no_face"
    assert cue_for_status("live") == "face_detected"


def test_unknown_cue_rejected(tmp_path):
    with pytest.raises(ValueError):
        get_cue_path("not_a_cue", tmp_path)


# ------------------------------------------------------------------- cooldown
def test_cooldown_suppresses_repeat_within_window():
    cd = SoundCooldown(cooldown_seconds=3.0)
    assert cd.should_play("face_detected", now=100.0) is True
    assert cd.should_play("face_detected", now=101.0) is False
    assert cd.should_play("face_detected", now=102.9) is False


def test_cooldown_allows_after_window():
    cd = SoundCooldown(cooldown_seconds=3.0)
    assert cd.should_play("face_detected", now=100.0) is True
    assert cd.should_play("face_detected", now=103.0) is True


def test_cooldown_reset_when_face_lost():
    cd = SoundCooldown(cooldown_seconds=3.0)
    assert cd.should_play("face_detected", now=100.0) is True
    cd.note_face_lost()
    assert cd.should_play("face_detected", now=100.5) is True


# ------------------------------------------------------------------ visualize
def _frame() -> np.ndarray:
    return np.zeros((240, 320, 3), dtype=np.uint8)


def _has_color(img: np.ndarray, bgr) -> bool:
    return bool(np.any(np.all(img == np.array(bgr, dtype=np.uint8), axis=2)))


@pytest.mark.parametrize("status", ["verified", "spoof_rejected"])
def test_annotate_draws_status_box_color(status):
    out = annotate_frame(_frame(), box=(100, 80, 80, 80), status=status,
                         liveness_score=0.9, verification_score=0.8)
    assert out.shape == _frame().shape
    assert _has_color(out, STATUS_COLORS_BGR[status])


def test_verified_and_spoof_box_colors_differ():
    box = (100, 80, 80, 80)
    green = annotate_frame(_frame(), box=box, status="verified")
    red = annotate_frame(_frame(), box=box, status="spoof_rejected")
    assert _has_color(green, STATUS_COLORS_BGR["verified"])
    assert not _has_color(green, STATUS_COLORS_BGR["spoof_rejected"])
    assert _has_color(red, STATUS_COLORS_BGR["spoof_rejected"])
    assert not np.array_equal(green, red)


def test_annotate_no_face_keeps_shape_and_input_untouched():
    frame = _frame()
    out = annotate_frame(frame, box=None, status="no_face", show_guide=True)
    assert out.shape == frame.shape
    assert np.array_equal(frame, _frame())  # input not mutated
    assert _has_color(out, STATUS_COLORS_BGR["no_face"])


def test_guide_oval_draws_and_keeps_shape():
    out = draw_face_guide_oval(_frame())
    assert out.shape == _frame().shape
    assert out.any()
