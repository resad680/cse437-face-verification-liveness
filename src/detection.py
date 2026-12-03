"""F1 — Face detection: classical Haar cascade vs deep YuNet.

Both detectors return the same :class:`FaceBox` type (box + confidence +
5 landmarks when available) so the rest of the pipeline is detector-agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class FaceBox:
    x: int
    y: int
    w: int
    h: int
    score: float = 1.0
    landmarks5: np.ndarray | None = field(default=None)  # (5, 2): eyes, nose, mouth corners

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


def _cv2():
    try:
        import cv2
        return cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("OpenCV is required: pip install -r requirements.txt") from exc


class HaarDetector:
    """Classical baseline (C5): OpenCV Haar cascade. No landmarks are produced."""

    name = "haar"

    def __init__(self, cascade_path: str = "builtin", scale_factor: float = 1.1,
                 min_neighbors: int = 5) -> None:
        cv2 = _cv2()
        path = (str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
                if cascade_path == "builtin" else cascade_path)
        self._cascade = cv2.CascadeClassifier(path)
        if self._cascade.empty():
            raise FileNotFoundError(f"Haar cascade failed to load: {path}")
        self._scale_factor, self._min_neighbors = scale_factor, min_neighbors

    def detect(self, image_bgr: np.ndarray) -> list[FaceBox]:
        cv2 = _cv2()
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(gray, self._scale_factor, self._min_neighbors)
        return [FaceBox(int(x), int(y), int(w), int(h), score=1.0) for x, y, w, h in faces]


class YuNetDetector:
    """Deep detector: OpenCV FaceDetectorYN (YuNet) — also returns 5 landmarks for F2."""

    name = "yunet"

    def __init__(self, model_path: str | Path, score_threshold: float = 0.9,
                 nms_threshold: float = 0.3, top_k: int = 5000,
                 input_size: tuple[int, int] = (640, 480)) -> None:
        model = Path(model_path)
        if not model.exists():
            raise FileNotFoundError(
                f"YuNet model not found at {model}. Download it with:\n"
                "  python scripts/download_models.py"
            )
        cv2 = _cv2()
        self._detector = cv2.FaceDetectorYN.create(
            str(model), "", input_size, score_threshold, nms_threshold, top_k)
        self._input_size = input_size

    def detect(self, image_bgr: np.ndarray) -> list[FaceBox]:
        h, w = image_bgr.shape[:2]
        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(image_bgr)
        out: list[FaceBox] = []
        if faces is None:
            return out
        for f in faces:
            landmarks = np.array(f[4:14], dtype=np.float64).reshape(5, 2)
            out.append(FaceBox(int(f[0]), int(f[1]), int(f[2]), int(f[3]),
                               score=float(f[14]), landmarks5=landmarks))
        return out


def crop_face(image: np.ndarray, box: FaceBox, margin: float = 0.2) -> np.ndarray:
    """Crop a face box with a fractional margin, clipped to the image."""
    h, w = image.shape[:2]
    mx, my = int(box.w * margin), int(box.h * margin)
    x0, y0 = max(0, box.x - mx), max(0, box.y - my)
    x1, y1 = min(w, box.x + box.w + mx), min(h, box.y + box.h + my)
    return image[y0:y1, x0:x1]
