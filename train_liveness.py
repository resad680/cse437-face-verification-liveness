#!/usr/bin/env python3
"""Train the F4 liveness models. THE train command (C10):

    python train_liveness.py --model classical   # LBP + SVM (stratified capped sample, see below)
    python train_liveness.py --model cnn         # fine-tune ResNet18 on the FULL CelebA-Spoof set
    python train_liveness.py --model cnn --resume  # continue from checkpoint_last.pt (Kaggle sessions)
    python train_liveness.py --model both

Trains ONLY on the CelebA-Spoof training list (subject-disjoint from test).
LCC-FASD is never trained on — it is the unseen cross-dataset test set (A4).
If the dataset is absent the script exits with download instructions.

Full-data note (user decision, 2026-12-04): the CNN trains on the FULL
CelebA-Spoof training list (625,537 images total, no subset cap). The
classical SVC cannot scale to that many LBP samples, so it is trained on a
stratified capped sample (``liveness.classical.max_train_samples`` in the
config, default 60,000) — evaluation still uses the FULL test list for both
models. Full-data CNN training also exceeds the brief's 1.5 GPU-hour
liveness budget; the actual GPU hours must be reported honestly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import DatasetMissingError, load_config, require_path  # noqa: E402

DOWNLOAD_HINT = ("python scripts/download_data.py --dataset celeba-spoof "
                 "(then place the official lists as described there)")


def load_list(root: Path, list_file: Path):
    """Parse a CelebA-Spoof list file -> (paths, labels, spoof_types)."""
    paths, labels, types = [], [], []
    for line in Path(list_file).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            paths.append(root / parts[0])
            labels.append(int(parts[1]))
            types.append(parts[2] if len(parts) > 2 else ("live" if parts[1] == "1" else "unknown"))
    return paths, labels, types


def stratified_cap(paths, labels, types, cap, seed: int = 42):
    """Indices of a stratified sample of at most ``cap`` items.

    Strata are (label, spoof_type) pairs, sampled proportionally with a fixed
    seed, so the capped classical training set keeps the full list's class
    and spoof-type mix. Returns all indices when ``cap`` is None or the list
    already fits.
    """
    import random

    n = len(paths)
    if cap is None or n <= int(cap):
        return list(range(n))
    cap = int(cap)
    strata: dict[tuple, list[int]] = {}
    for i, key in enumerate(zip(labels, types)):
        strata.setdefault(key, []).append(i)
    rng = random.Random(seed)
    chosen: list[int] = []
    for idxs in strata.values():
        take = max(1, round(cap * len(idxs) / n))
        chosen.extend(rng.sample(idxs, min(take, len(idxs))))
    if len(chosen) > cap:  # rounding overshoot: trim proportionally at random
        chosen = rng.sample(chosen, cap)
    return sorted(chosen)


def train_classical(cfg: dict) -> Path:
    import cv2
    import numpy as np

    from src.liveness import ClassicalLivenessSVM

    paths_cfg = cfg["paths"]
    root = Path(paths_cfg["celeba_spoof_root"])
    list_file = require_path(paths_cfg["celeba_train_list"], "CelebA-Spoof train list", DOWNLOAD_HINT)
    paths, labels, types = load_list(root, list_file)
    svm_cfg = cfg["liveness"]["classical"]
    # SVC scalability cap (see module docstring): select the stratified
    # sample BEFORE loading any images, so full-data lists stay feasible.
    cap = svm_cfg.get("max_train_samples")
    idx = stratified_cap(paths, labels, types, cap, seed=int(cfg.get("seed", 42)))
    if len(idx) < len(paths):
        print(f"Classical SVM: stratified cap {len(idx)}/{len(paths)} training images "
              f"(max_train_samples={cap}); the CNN uses the full list and BOTH are "
              f"evaluated on the full test list.")
    images = []
    for i in idx:
        p = paths[i]
        img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(f"CelebA-Spoof image listed but missing: {p}")
        images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    model = ClassicalLivenessSVM(C=svm_cfg["svm_C"], gamma=svm_cfg["svm_gamma"],
                                 lbp_points=svm_cfg["lbp_points"], lbp_radius=svm_cfg["lbp_radius"])
    model.fit(images, np.array([labels[i] for i in idx]))
    out = Path(svm_cfg["model_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"Classical LBP+SVM trained on {len(images)} images -> {out}")
    return out


def train_cnn(cfg: dict, resume: bool = False) -> Path:
    from src.liveness_cnn import train_cnn as _train

    paths_cfg = cfg["paths"]
    train_list = require_path(paths_cfg["celeba_train_list"], "CelebA-Spoof train list", DOWNLOAD_HINT)
    # Validation = first 10% of the training list's subjects are NOT split off
    # here; use the test list only for final reporting. For early stopping we
    # carve a validation list if one exists next to the train list.
    val_list = Path(paths_cfg["celeba_train_list"]).with_name("val_list.txt")
    if not val_list.exists():
        raise DatasetMissingError(
            "A validation list is required for CNN early stopping (thresholds/early "
            "stopping must not use the test list, C4). Create data/celeba_spoof/val_list.txt "
            "from training subjects only, in the same line format.")
    cnn_cfg = cfg["liveness"]["cnn"]
    out = Path(cnn_cfg["model_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = _train(train_list, val_list, paths_cfg["celeba_spoof_root"], cnn_cfg, out,
                     resume=resume)
    print(f"CNN trained: {summary}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["classical", "cnn", "both"], required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="CNN only: resume from the per-epoch checkpoint "
                         "(liveness.cnn.checkpoint_file) if one exists.")
    args = ap.parse_args()
    cfg = load_config(args.config)
    try:
        if args.model in ("classical", "both"):
            train_classical(cfg)
        if args.model in ("cnn", "both"):
            train_cnn(cfg, resume=args.resume)
    except DatasetMissingError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
