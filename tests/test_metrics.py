"""Unit tests for the PAD / verification metrics on synthetic scores."""
import numpy as np
import pytest

from src.metrics import (apcer_bpcer_acer, cosine_similarity, open_set_dir,
                         pad_metrics_by_type, tar_at_far, threshold_for_far,
                         verification_accuracy)


def test_cosine_similarity():
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)


def test_apcer_bpcer_acer_perfect_and_worst():
    labels = np.array([1, 1, 0, 0])
    perfect = apcer_bpcer_acer(np.array([0.9, 0.8, 0.2, 0.1]), labels, 0.5)
    assert perfect == {"apcer": 0.0, "bpcer": 0.0, "acer": 0.0, "n_attack": 2, "n_bonafide": 2}
    worst = apcer_bpcer_acer(np.array([0.1, 0.2, 0.9, 0.8]), labels, 0.5)
    assert worst["apcer"] == 1.0 and worst["bpcer"] == 1.0 and worst["acer"] == 1.0


def test_apcer_counts_only_attacks_accepted():
    labels = np.array([1, 1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.9, 0.1, 0.9, 0.1, 0.1, 0.1])  # 1/4 attacks accepted, 1/3 bona rejected
    m = apcer_bpcer_acer(scores, labels, 0.5)
    assert m["apcer"] == pytest.approx(0.25)
    assert m["bpcer"] == pytest.approx(1 / 3)
    assert m["acer"] == pytest.approx((0.25 + 1 / 3) / 2)


def test_pad_metrics_by_type():
    labels = np.array([1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.9, 0.9, 0.1, 0.1, 0.1])
    types = np.array(["live", "live", "print", "print", "replay", "replay"])
    out = pad_metrics_by_type(scores, labels, types, 0.5)
    assert out["print"]["apcer"] == pytest.approx(0.5)
    assert out["replay"]["apcer"] == pytest.approx(0.0)
    assert out["overall"]["apcer"] == pytest.approx(0.25)


def test_tar_at_far_perfect_separation():
    genuine = np.array([0.9, 0.85, 0.95, 0.8])
    impostor = np.array([0.1, 0.2, 0.15, 0.05])
    out = tar_at_far(genuine, impostor, far=0.01)
    assert out["tar"] == pytest.approx(1.0)
    # With only 4 impostor samples the finest nonzero FAR step is 25%, so we
    # assert on the threshold itself: it must sit at the top impostor score.
    assert out["threshold"] == pytest.approx(impostor.max())


def test_verification_accuracy():
    scores = np.array([0.9, 0.2, 0.8, 0.1])
    labels = np.array([1, 0, 1, 0])
    assert verification_accuracy(scores, labels, 0.5) == pytest.approx(1.0)


def test_open_set_dir_and_threshold():
    unknown = np.linspace(0.0, 0.5, 101)
    thr = threshold_for_far(unknown, far=0.01)
    known_sims = np.array([0.9, 0.8, 0.2])
    known_correct = np.array([True, True, True])
    out = open_set_dir(known_sims, known_correct, unknown, thr)
    assert out["false_alarm_rate"] <= 0.02
    assert out["dir"] == pytest.approx(2 / 3)
