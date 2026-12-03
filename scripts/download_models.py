#!/usr/bin/env python3
"""Download the YuNet face-detection model (OpenCV Zoo, Apache-2.0).

Usage: python scripts/download_models.py
ArcFace (`buffalo_l`) weights are downloaded automatically by InsightFace on
first use; they are for academic use only and are never committed (models/
is git-ignored).
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")


def main() -> int:
    dest = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"Already present: {dest}")
        return 0
    print(f"Downloading YuNet from {YUNET_URL}")
    urllib.request.urlretrieve(YUNET_URL, dest)
    print(f"Saved to {dest} ({dest.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
