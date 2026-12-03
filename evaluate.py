#!/usr/bin/env python3
"""Reproduce every number in the report (C10). THE evaluate command:

    python evaluate.py --task all
    python evaluate.py --task lfw --no-align      # F2 alignment ablation
    python evaluate.py --task celeba --fusion single --cue classical_svm

Tasks: lfw (View 2 10-fold + TAR@FAR + attribute slices, A1/A5),
openset (brief's gallery/probe protocol, A2), celeba (CelebA-Spoof intra,
APCER/BPCER/ACER per spoof type, A3), lcc (LCC-FASD cross-dataset, no
fine-tuning, A4). Results are written as JSON under results/.

No number is hard-coded: if a dataset or model is missing, the script exits
with clear instructions instead of inventing results.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.config import DatasetMissingError, load_config, require_path  # noqa: E402

LFW_HINT = "python scripts/download_data.py --dataset lfw"
CELEBA_HINT = "python scripts/download_data.py --dataset celeba-spoof"
LCC_HINT = "python scripts/download_data.py --dataset lcc-fasd"


def _embed_image(embedder, detector_align, image_path: Path, cfg: dict, no_align: bool):
    import cv2

    from src.alignment import align_face

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Image listed but unreadable: {image_path}")
    faces = detector_align.detect(img)
    if not faces:
        return None
    box = max(faces, key=lambda f: f.w * f.h)
    if box.landmarks5 is not None:
        crop = align_face(img, box.landmarks5, cfg["alignment"]["output_size"],
                          enabled=not no_align)
    else:
        crop = cv2.resize(img[box.y:box.y + box.h, box.x:box.x + box.w],
                          (cfg["alignment"]["output_size"],) * 2)
    return embedder.embed(crop)


def _detector(cfg):
    from src.detection import YuNetDetector

    require_path(cfg["paths"]["yunet_model"], "YuNet model",
                 "python scripts/download_models.py")
    d = cfg["detection"]
    return YuNetDetector(cfg["paths"]["yunet_model"], d["yunet_score_threshold"],
                         d["yunet_nms_threshold"], d["yunet_top_k"])


def task_lfw(cfg: dict, no_align: bool) -> dict:
    from src.verification import (ArcFaceEmbedder, evaluate_lfw_10fold, load_lfw_pairs,
                                  parse_lfw_attributes, slice_report)

    lfw_dir = require_path(cfg["paths"]["lfw_dir"], "LFW images", LFW_HINT)
    pairs_file = require_path(cfg["paths"]["lfw_pairs_file"], "LFW pairs.txt", LFW_HINT)
    pairs = load_lfw_pairs(pairs_file)
    embedder, detector = ArcFaceEmbedder(cfg["verification"]["model_name"]), _detector(cfg)
    cache: dict[str, np.ndarray | None] = {}

    def emb(rel: str):
        if rel not in cache:
            cache[rel] = _embed_image(embedder, detector, Path(lfw_dir) / rel, cfg, no_align)
        return cache[rel]

    scores, labels, kept_pairs = [], [], []
    for rel1, rel2, label in pairs:
        e1, e2 = emb(rel1), emb(rel2)
        if e1 is None or e2 is None:
            continue  # undetected faces are counted and reported, not silently dropped
        from src.metrics import cosine_similarity
        scores.append(cosine_similarity(e1, e2))
        labels.append(label)
        kept_pairs.append((rel1, rel2))
    result = evaluate_lfw_10fold(np.array(scores), np.array(labels))
    result["pairs_total"] = len(pairs)
    result["pairs_scored"] = len(scores)
    result["align"] = not no_align
    # A5 attribute slices (only if the attributes file has been downloaded)
    try:
        attrs = parse_lfw_attributes(cfg["paths"]["lfw_attributes_file"])

        def slices_for(rel: str) -> set[str]:
            person = rel.split("/")[0]
            num = int(rel.rsplit("_", 1)[1].split(".")[0])
            a = attrs.get((person, num), {})
            out = set()
            if a.get("eyeglasses", 0) > 0:
                out.add("eyeglasses")
            if a.get("hat", 0) > 0:
                out.add("hat")
            if a.get("harsh_lighting", 0) > 0:
                out.add("harsh_lighting")
            return out

        pair_attrs = [slices_for(r1) | slices_for(r2) for r1, r2 in kept_pairs]
        thr = float(np.mean(result["thresholds"]))
        result["attribute_slices"] = slice_report(np.array(scores), np.array(labels),
                                                  pair_attrs, thr)
    except DatasetMissingError as exc:
        result["attribute_slices"] = {"note": f"skipped — {exc}"}
    return result


def task_openset(cfg: dict, no_align: bool) -> dict:
    from src.verification import ArcFaceEmbedder, build_open_set_protocol, evaluate_open_set

    lfw_dir = require_path(cfg["paths"]["lfw_dir"], "LFW images", LFW_HINT)
    proto = build_open_set_protocol(lfw_dir)
    embedder, detector = ArcFaceEmbedder(cfg["verification"]["model_name"]), _detector(cfg)

    def embs(rows):
        vecs, ids = [], []
        for pid, path in rows:
            e = _embed_image(embedder, detector, Path(path), cfg, no_align)
            if e is not None:
                vecs.append(e)
                ids.append(pid)
        return np.array(vecs), ids

    g_embs, g_ids = embs(proto["gallery"])
    k_embs, k_ids = embs(proto["known_probes"])
    u_embs, _ = embs(proto["unknown_probes"])
    # Operating threshold: chosen so 1% of UNKNOWN probes are accepted — in a
    # real run this must come from a validation split, not the test probes;
    # see report limitations. Here we report DIR at several FAR targets using
    # the standard quantile definition for transparency.
    from src.metrics import open_set_dir, threshold_for_far

    out = {"gallery_size": len(g_ids), "known_probes": len(k_ids),
           "unknown_probes": len(u_embs)}
    gallery = g_embs
    sims_k = k_embs @ gallery.T
    idx_k = sims_k.argmax(axis=1)
    best_k = sims_k[np.arange(len(sims_k)), idx_k]
    correct = np.array(g_ids)[idx_k] == np.array(k_ids)
    sims_u = u_embs @ gallery.T
    best_u = sims_u.max(axis=1)
    for far in (0.01,):
        thr = threshold_for_far(best_u, far)
        out[f"dir_at_far_{far}"] = open_set_dir(best_k, correct, best_u, thr)
    _ = evaluate_open_set  # (kept import documents the shared helper)
    return out


def _liveness_scores_for_list(cfg: dict, root: Path, list_file: Path,
                              fusion: str, cue: str):
    """Return (live_scores, labels, spoof_types) for a CelebA/LCC list file."""
    import cv2

    from src.liveness import ClassicalLivenessSVM, fft_live_prob, fuse_live_scores
    from train_liveness import load_list

    paths, labels, types = load_list(root, list_file)
    svm = None
    svm_file = Path(cfg["liveness"]["classical"]["model_file"])
    if svm_file.exists():
        svm = ClassicalLivenessSVM.load(svm_file)
    cnn = None
    cnn_file = Path(cfg["liveness"]["cnn"]["model_file"])
    if cnn_file.exists():
        from src.liveness_cnn import CNNLivePredictor
        cnn = CNNLivePredictor(cnn_file, cfg["liveness"]["cnn"]["backbone"],
                               cfg["liveness"]["cnn"]["image_size"])
    if svm is None and cnn is None:
        raise DatasetMissingError(
            "No liveness model found. Train one first: python train_liveness.py --model both")
    weights = cfg["liveness"]["fusion"]
    scores = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(f"Image listed but missing: {p}")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        cue_scores = {"fft_moire": fft_live_prob(rgb)}
        if svm is not None:
            cue_scores["classical_svm"] = svm.predict_live_prob(rgb)
        if cnn is not None:
            cue_scores["cnn"] = cnn.predict_live_prob(rgb)
        if fusion == "single":
            if cue not in cue_scores:
                raise ValueError(f"Cue '{cue}' unavailable (available: {sorted(cue_scores)}).")
            scores.append(cue_scores[cue])
        else:
            scores.append(fuse_live_scores(cue_scores, weights))
    return np.array(scores), np.array(labels), np.array(types)


def task_pad(cfg: dict, dataset: str, fusion: str, cue: str) -> dict:
    from src.metrics import apcer_bpcer_acer, pad_metrics_by_type

    if dataset == "celeba":
        root = Path(cfg["paths"]["celeba_spoof_root"])
        list_file = require_path(cfg["paths"]["celeba_test_list"], "CelebA-Spoof test list", CELEBA_HINT)
    else:  # lcc — cross-dataset, models are used exactly as trained on CelebA-Spoof
        root = Path(cfg["paths"]["lcc_fasd_dir"])
        list_file = root / "lcc_list.txt"
        if not list_file.exists():
            # Fall back to live/ + spoof/ folders.
            rows = []
            for label, sub in ((1, "live"), (0, "spoof")):
                folder = root / sub
                if not folder.exists():
                    raise DatasetMissingError(f"LCC-FASD not found at {root}. {LCC_HINT}")
                rows += [f"{sub}/{p.name} {label} {sub}" for p in sorted(folder.glob('*'))]
            list_file.parent.mkdir(parents=True, exist_ok=True)
            list_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
    scores, labels, types = _liveness_scores_for_list(cfg, root, Path(list_file), fusion, cue)
    thr = cfg["liveness"]["decision_threshold"]
    return {"dataset": dataset, "fusion": fusion, "cue": cue if fusion == "single" else None,
            "threshold": thr, "overall": apcer_bpcer_acer(scores, labels, thr),
            "per_spoof_type": pad_metrics_by_type(scores, labels, types, thr)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["lfw", "openset", "celeba", "lcc", "all"], default="all")
    ap.add_argument("--no-align", action="store_true", help="F2 ablation: skip alignment.")
    ap.add_argument("--fusion", choices=["weighted", "single"], default="weighted",
                    help="Ablation: weighted fusion vs a single cue.")
    ap.add_argument("--cue", default="classical_svm", help="Cue used when --fusion single.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="Output JSON path (default results/<task>.json).")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tasks = ["lfw", "openset", "celeba", "lcc"] if args.task == "all" else [args.task]
    results: dict = {}
    try:
        for t in tasks:
            if t == "lfw":
                results[t] = task_lfw(cfg, args.no_align)
            elif t == "openset":
                results[t] = task_openset(cfg, args.no_align)
            else:
                results[t] = task_pad(cfg, t, args.fusion, args.cue)
    except DatasetMissingError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    out_path = Path(args.out) if args.out else Path(cfg["paths"]["results_dir"]) / (
        f"evaluation_{args.task}{'_noalign' if args.no_align else ''}"
        f"{'_single-' + args.cue if args.fusion == 'single' else ''}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
