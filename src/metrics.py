"""Evaluation metrics (pure NumPy, unit-tested).

Verification: accuracy at a threshold, TAR@FAR.
PAD (ISO/IEC 30107-3): APCER, BPCER, ACER.
Open-set: Detection & Identification Rate (DIR) at a false-alarm rate.
"""
from __future__ import annotations

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two embedding vectors."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def verification_accuracy(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    """Fraction of pairs classified correctly. labels: 1 = same identity, 0 = different."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if scores.size == 0:
        raise ValueError("No pairs supplied.")
    return float(np.mean((scores >= threshold).astype(int) == labels))


def best_threshold(scores: np.ndarray, labels: np.ndarray,
                    candidates: np.ndarray | None = None) -> float:
    """Threshold with the highest accuracy on the supplied (validation/fold) data only (C4)."""
    scores = np.asarray(scores, dtype=float)
    if candidates is None:
        candidates = np.unique(scores)
    accs = [verification_accuracy(scores, labels, t) for t in candidates]
    return float(candidates[int(np.argmax(accs))])


def tar_at_far(genuine_scores: np.ndarray, impostor_scores: np.ndarray,
               far: float = 0.01) -> dict[str, float]:
    """True Accept Rate at a target False Accept Rate.

    The operating threshold is the (1 - FAR) quantile of impostor scores;
    TAR is the fraction of genuine scores at or above it.
    """
    genuine = np.asarray(genuine_scores, dtype=float)
    impostor = np.asarray(impostor_scores, dtype=float)
    if genuine.size == 0 or impostor.size == 0:
        raise ValueError("Need both genuine and impostor scores.")
    # method="higher" picks an actual impostor score, so the achieved FAR on
    # finite samples never exceeds the target just because of interpolation.
    threshold = float(np.quantile(impostor, 1.0 - far, method="higher"))
    tar = float(np.mean(genuine >= threshold))
    achieved_far = float(np.mean(impostor >= threshold))
    return {"threshold": threshold, "tar": tar, "far_target": far, "far_achieved": achieved_far}


def apcer_bpcer_acer(live_scores: np.ndarray, labels: np.ndarray,
                     threshold: float = 0.5) -> dict[str, float]:
    """ISO/IEC 30107-3 PAD metrics.

    ``live_scores`` = P(live); ``labels``: 1 = bona fide (live), 0 = attack (spoof).
    APCER: attacks wrongly accepted as live / all attacks.
    BPCER: bona fide wrongly rejected as attacks / all bona fide.
    ACER:  mean of the two.
    """
    scores = np.asarray(live_scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    pred_live = scores >= threshold
    attacks = labels == 0
    bona = labels == 1
    if attacks.sum() == 0 or bona.sum() == 0:
        raise ValueError("Need both attack and bona-fide samples.")
    apcer = float(np.mean(pred_live[attacks]))
    bpcer = float(np.mean(~pred_live[bona]))
    return {"apcer": apcer, "bpcer": bpcer, "acer": (apcer + bpcer) / 2.0,
            "n_attack": int(attacks.sum()), "n_bonafide": int(bona.sum())}


def pad_metrics_by_type(live_scores: np.ndarray, labels: np.ndarray,
                        spoof_types: np.ndarray, threshold: float = 0.5) -> dict[str, dict[str, float]]:
    """APCER per spoof type (A3) plus the overall row. Bona-fide rows share the global BPCER."""
    overall = apcer_bpcer_acer(live_scores, labels, threshold)
    out: dict[str, dict[str, float]] = {"overall": overall}
    scores = np.asarray(live_scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    for t in sorted(set(np.asarray(spoof_types).tolist())):
        mask = (np.asarray(spoof_types) == t) & (labels == 0)
        if mask.sum() == 0:
            continue
        apcer_t = float(np.mean(scores[mask] >= threshold))
        out[str(t)] = {"apcer": apcer_t, "bpcer": overall["bpcer"],
                       "acer": (apcer_t + overall["bpcer"]) / 2.0,
                       "n_attack": int(mask.sum()), "n_bonafide": overall["n_bonafide"]}
    return out


def open_set_dir(known_sims: np.ndarray, known_correct: np.ndarray,
                 unknown_sims: np.ndarray, threshold: float) -> dict[str, float]:
    """Open-set Detection & Identification Rate at an operating threshold (A2).

    known_sims: best gallery similarity of each known probe; known_correct:
    whether the best match was the true identity; unknown_sims: best gallery
    similarity of each unknown probe. FAR here = fraction of unknown probes
    accepted (similarity >= threshold).
    """
    known_sims = np.asarray(known_sims, dtype=float)
    known_correct = np.asarray(known_correct, dtype=bool)
    unknown_sims = np.asarray(unknown_sims, dtype=float)
    if known_sims.size == 0 or unknown_sims.size == 0:
        raise ValueError("Need known and unknown probes.")
    dir_rate = float(np.mean(known_correct & (known_sims >= threshold)))
    far = float(np.mean(unknown_sims >= threshold))
    return {"dir": dir_rate, "false_alarm_rate": far, "threshold": float(threshold)}


def threshold_for_far(unknown_sims: np.ndarray, far: float = 0.01) -> float:
    """Similarity threshold that accepts only ``far`` of unknown probes (validation data only)."""
    return float(np.quantile(np.asarray(unknown_sims, dtype=float), 1.0 - far, method="higher"))
