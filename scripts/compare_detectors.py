#!/usr/bin/env python3
"""F1 comparison: Haar (classical) vs YuNet (deep) on a folder of images.

Reports, per detector: detection rate (fraction of images with >= 1 face),
mean faces per image, and FPS. Use on LFW / CelebA-Spoof image folders.

Usage: python scripts/compare_detectors.py --folder data/lfw/lfw-deepfunneled --max-images 500
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DatasetMissingError, load_config, require_path  # noqa: E402


def run_detector(detector, image_paths) -> dict:
    import cv2

    detected, total_faces, start = 0, 0, time.perf_counter()
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        faces = detector.detect(img)
        detected += int(len(faces) > 0)
        total_faces += len(faces)
    elapsed = time.perf_counter() - start
    n = len(image_paths)
    return {"detector": detector.name, "images": n,
            "detection_rate": detected / n if n else 0.0,
            "mean_faces_per_image": total_faces / n if n else 0.0,
            "fps": n / elapsed if elapsed > 0 else 0.0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--max-images", type=int, default=500)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    folder = require_path(args.folder, "Image folder", "see scripts/download_data.py")
    paths = sorted(Path(folder).rglob("*.jpg"))[: args.max_images]
    if not paths:
        print(f"No .jpg images under {folder}", file=sys.stderr)
        return 2

    from src.detection import HaarDetector, YuNetDetector

    results = [run_detector(HaarDetector(cfg["detection"]["haar_cascade"]), paths)]
    try:
        require_path(cfg["paths"]["yunet_model"], "YuNet model", "python scripts/download_models.py")
    except DatasetMissingError as exc:
        for r in results:
            print(f"{r['detector']:>6}: detection_rate={r['detection_rate']:.3f} "
                  f"faces/img={r['mean_faces_per_image']:.2f} fps={r['fps']:.1f} (n={r['images']})")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    d = cfg["detection"]
    results.append(run_detector(YuNetDetector(cfg["paths"]["yunet_model"],
                                              d["yunet_score_threshold"], d["yunet_nms_threshold"],
                                              d["yunet_top_k"]), paths))
    for r in results:
        print(f"{r['detector']:>6}: detection_rate={r['detection_rate']:.3f} "
              f"faces/img={r['mean_faces_per_image']:.2f} fps={r['fps']:.1f} (n={r['images']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
