"""F3 — Face verification with a pretrained ArcFace model (InsightFace `buffalo_l`).

Embeddings are compared with cosine similarity. Thresholds are chosen by
cross-validation on the LFW View 2 folds (never on the fold being tested, C4).
The open-set protocol follows the brief: gallery = one image per identity
with >= 2 images; probes = their remaining images (known) + every image of
single-image identities (unknown).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import metrics


class ArcFaceEmbedder:
    """Lazy InsightFace wrapper — importing this module never requires insightface."""

    def __init__(self, model_name: str = "buffalo_l",
                 providers: list[str] | None = None) -> None:
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "insightface is required for ArcFace embeddings: "
                "pip install -r requirements.txt") from exc
        self._app = FaceAnalysis(name=model_name,
                                 providers=providers or ["CPUExecutionProvider"])
        self._app.prepare(ctx_id=-1, det_size=(640, 640))

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        """512-d L2-normalised embedding of an aligned 112x112 BGR face crop."""
        faces = self._app.get(aligned_bgr)
        if not faces:
            # InsightFace can embed a pre-aligned crop directly via its model.
            emb = self._app.models["recognition"].get_feat(aligned_bgr)
            vec = np.asarray(emb, dtype=np.float64).ravel()
        else:
            vec = np.asarray(faces[0].normed_embedding, dtype=np.float64).ravel()
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


def load_lfw_pairs(pairs_file: str | Path) -> list[tuple[str, str, int]]:
    """Parse the official LFW pairs.txt (View 2: 10 folds x 600 pairs).

    Returns (image_rel_path_1, image_rel_path_2, label) entries where image
    paths are relative to the LFW image root, label 1 = same person.
    """
    pairs: list[tuple[str, str, int]] = []
    lines = Path(pairs_file).read_text(encoding="utf-8").strip().splitlines()
    for line in lines[1:]:  # first line is the "10 300" header
        parts = line.split()
        if len(parts) == 3:  # same person: name, idx1, idx2
            name, i, j = parts
            pairs.append((f"{name}/{name}_{int(i):04d}.jpg", f"{name}/{name}_{int(j):04d}.jpg", 1))
        elif len(parts) == 4:  # different people
            n1, i, n2, j = parts
            pairs.append((f"{n1}/{n1}_{int(i):04d}.jpg", f"{n2}/{n2}_{int(j):04d}.jpg", 0))
    return pairs


def evaluate_lfw_10fold(pair_scores: np.ndarray, pair_labels: np.ndarray,
                        folds: int = 10) -> dict:
    """Standard LFW View 2 protocol.

    For each held-out fold, the threshold is selected on the other 9 folds
    (cross-validation, F3/C4), then accuracy is measured on the held-out fold.
    Also pools genuine/impostor scores for TAR@FAR=1% (A1).
    """
    scores = np.asarray(pair_scores, dtype=float)
    labels = np.asarray(pair_labels, dtype=int)
    if scores.size % folds != 0:
        raise ValueError(f"{scores.size} pairs do not divide evenly into {folds} folds.")
    per_fold = scores.size // folds
    fold_acc, thresholds = [], []
    for f in range(folds):
        test_idx = np.arange(f * per_fold, (f + 1) * per_fold)
        train_idx = np.setdiff1d(np.arange(scores.size), test_idx)
        thr = metrics.best_threshold(scores[train_idx], labels[train_idx])
        thresholds.append(thr)
        fold_acc.append(metrics.verification_accuracy(scores[test_idx], labels[test_idx], thr))
    tar = metrics.tar_at_far(scores[labels == 1], scores[labels == 0], far=0.01)
    return {"mean_accuracy": float(np.mean(fold_acc)), "std_accuracy": float(np.std(fold_acc)),
            "fold_accuracies": [float(a) for a in fold_acc], "thresholds": thresholds,
            "tar_at_far_1pct": tar}


def build_open_set_protocol(lfw_dir: str | Path) -> dict[str, list]:
    """Build the brief's open-set protocol from an LFW image tree (name/name_XXXX.jpg).

    gallery: first image of each identity with >= 2 images.
    known_probes: their other images. unknown_probes: all images of
    single-image identities.
    """
    root = Path(lfw_dir)
    if not root.exists():
        from .config import DatasetMissingError
        raise DatasetMissingError(
            f"LFW directory not found: {root}. Run: python scripts/download_data.py --dataset lfw")
    gallery, known, unknown = [], [], []
    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        images = sorted(person_dir.glob("*.jpg"))
        if len(images) >= 2:
            gallery.append((person_dir.name, str(images[0])))
            known.extend((person_dir.name, str(p)) for p in images[1:])
        elif len(images) == 1:
            unknown.append((person_dir.name, str(images[0])))
    return {"gallery": gallery, "known_probes": known, "unknown_probes": unknown}


def evaluate_open_set(gallery_embs: np.ndarray, gallery_ids: list[str],
                      known_embs: np.ndarray, known_ids: list[str],
                      unknown_embs: np.ndarray, threshold: float) -> dict:
    """Rank-1 identification with rejection. Embeddings must be L2-normalised."""
    gallery = np.asarray(gallery_embs, dtype=float)
    gallery_ids_arr = np.asarray(gallery_ids)

    def best(embs: np.ndarray):
        sims = np.asarray(embs, dtype=float) @ gallery.T
        idx = sims.argmax(axis=1)
        return sims[np.arange(len(sims)), idx], gallery_ids_arr[idx]

    known_sims, known_pred = best(np.asarray(known_embs, dtype=float))
    unknown_sims, _ = best(np.asarray(unknown_embs, dtype=float))
    correct = known_pred == np.asarray(known_ids)
    return metrics.open_set_dir(known_sims, correct, unknown_sims, threshold)


# Attributes named in the brief for A5 slice reporting (columns of the LFW
# attributes file of Kumar et al.). Values are graded scores; a slice is the
# subset of pairs where either image has the attribute score above ``cut``.
ATTRIBUTE_COLUMNS = {"eyeglasses": "Eyeglasses", "hat": "Wearing Hat",
                     "harsh_lighting": "Harsh Lighting"}


def parse_lfw_attributes(attributes_file: str | Path) -> dict[tuple[str, int], dict[str, float]]:
    """Parse lfw_attributes.txt -> {(person, image_number): {attribute: score}}.

    The file has two header lines; columns are tab-separated: person, imagenum,
    then 73 attribute scores. Returns an empty dict with a clear error upstream
    if the file is absent (handled by evaluate.py).
    """
    path = Path(attributes_file)
    if not path.exists():
        from .config import DatasetMissingError
        raise DatasetMissingError(
            f"LFW attributes file not found: {path}. Download lfw_attributes.txt from the "
            "link on https://vis-www.cs.umass.edu/lfw/ and place it there.")
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[1].split("\t") if len(lines) > 1 else []
    col = {name: i for i, name in enumerate(header)}
    out: dict[tuple[str, int], dict[str, float]] = {}
    for line in lines[2:]:
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        person, num = parts[0], int(parts[1])
        out[(person, num)] = {short: float(parts[col[long]])
                              for short, long in ATTRIBUTE_COLUMNS.items() if long in col}
    return out


def slice_report(pair_scores: np.ndarray, pair_labels: np.ndarray,
                 pair_attributes: list[set[str]], threshold: float,
                 min_pairs: int = 10) -> dict[str, dict]:
    """Verification accuracy per attribute slice (A5).

    ``pair_attributes[i]`` is the set of slice names (from ATTRIBUTE_COLUMNS)
    that apply to pair i. Slices with too few pairs are reported as such
    instead of giving a misleading number.
    """
    scores = np.asarray(pair_scores, dtype=float)
    labels = np.asarray(pair_labels, dtype=int)
    report: dict[str, dict] = {}
    overall = metrics.verification_accuracy(scores, labels, threshold)
    report["overall"] = {"accuracy": overall, "n_pairs": int(scores.size)}
    for name in ATTRIBUTE_COLUMNS:
        idx = [i for i, attrs in enumerate(pair_attributes) if name in attrs]
        if len(idx) < min_pairs:
            report[name] = {"accuracy": None, "n_pairs": len(idx),
                            "note": f"fewer than {min_pairs} pairs — not reported"}
        else:
            acc = metrics.verification_accuracy(scores[idx], labels[idx], threshold)
            report[name] = {"accuracy": acc, "n_pairs": len(idx),
                            "gap_vs_overall_pp": (overall - acc) * 100.0}
    return report
