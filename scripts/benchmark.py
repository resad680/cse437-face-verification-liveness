#!/usr/bin/env python3
"""C9 / A6 latency benchmark: mean + p95 latency and FPS at 640x480.

Runs the detection + alignment + FFT-cue stages (the parts that need no
trained model or dataset) on a synthetic 640x480 frame for >= 100 runs after
warm-up, excluding model loading. If YuNet weights are absent, Haar is used
and the substitution is stated in the output — pass --image <path> to
benchmark on a real face image instead of the synthetic frame.

Usage: python scripts/benchmark.py [--image path/to/face.jpg] [--runs 100]
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default=None)
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    bench = cfg.get("benchmark", {})
    runs = args.runs or bench.get("runs", 100)
    warmup = bench.get("warmup_runs", 5)
    width, height = bench.get("width", 640), bench.get("height", 480)

    import cv2

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"Could not read image: {args.image}", file=sys.stderr)
            return 2
        frame = cv2.resize(frame, (width, height))
    else:
        rng = np.random.default_rng(cfg.get("seed", 42))
        frame = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)

    # Detector: YuNet if available, else Haar (stated honestly in the report).
    from src.detection import HaarDetector, YuNetDetector

    yunet_path = Path(cfg["paths"]["yunet_model"])
    if yunet_path.exists():
        d = cfg["detection"]
        detector = YuNetDetector(yunet_path, d["yunet_score_threshold"],
                                 d["yunet_nms_threshold"], d["yunet_top_k"])
        detector_name = "yunet"
    else:
        detector = HaarDetector(cfg["detection"]["haar_cascade"])
        detector_name = "haar (YuNet model absent — run scripts/download_models.py)"

    from src.alignment import align_face
    from src.liveness import fft_live_prob

    def one_run() -> None:
        faces = detector.detect(frame)
        if faces:
            box = faces[0]
            if box.landmarks5 is not None:
                aligned = align_face(frame, box.landmarks5,
                                     cfg["alignment"]["output_size"],
                                     cfg["alignment"]["enabled"])
            else:
                aligned = cv2.resize(frame[max(0, box.y):box.y + box.h,
                                           max(0, box.x):box.x + box.w], (112, 112))
            _ = fft_live_prob(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))

    for _ in range(warmup):
        one_run()
    latencies_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        one_run()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(latencies_ms)
    mean_ms, p95_ms = float(arr.mean()), float(np.percentile(arr, 95))
    print(f"Hardware: {platform.platform()} | CPU: {platform.processor() or 'n/a'}")
    print(f"Detector: {detector_name} | Frame: {width}x{height} | Runs: {runs} (warm-up {warmup})")
    print(f"Mean latency: {mean_ms:.2f} ms | p95 latency: {p95_ms:.2f} ms | "
          f"FPS (from mean): {1000.0 / mean_ms:.1f}")
    print("Note: embedding (ArcFace) and trained liveness cues are excluded unless "
          "their models are present; re-run on the target laptop for the A6 figure.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
