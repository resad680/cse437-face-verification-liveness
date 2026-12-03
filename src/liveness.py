"""F4 — Presentation-attack detection: classical SVM cue, CNN cue, fusion.

(a) Classical: LBP histograms in HSV+YCbCr (see lbp_features) + an SVM.
(b) Deep: a fine-tuned MobileNetV3-Small / ResNet18 (see liveness_cnn).
Plus the optional FFT moire cue, combined by weighted score-level fusion.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from .lbp_features import extract_lbp_features, fft_moire_score


class ClassicalLivenessSVM:
    """LBP colour-texture features + StandardScaler + SVM (probability output)."""

    def __init__(self, C: float = 1.0, gamma: str = "scale",
                 lbp_points: int = 8, lbp_radius: int = 1) -> None:
        self.C, self.gamma = C, gamma
        self.lbp_points, self.lbp_radius = lbp_points, lbp_radius
        self._model = None  # sklearn Pipeline, created in fit()

    def features(self, image_rgb: np.ndarray) -> np.ndarray:
        return extract_lbp_features(image_rgb, self.lbp_points, self.lbp_radius)

    def fit(self, images_rgb: list[np.ndarray], labels: np.ndarray) -> "ClassicalLivenessSVM":
        """labels: 1 = live (bona fide), 0 = spoof (attack)."""
        try:
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.svm import SVC
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("scikit-learn is required: pip install -r requirements.txt") from exc
        x = np.stack([self.features(im) for im in images_rgb])
        self._model = make_pipeline(StandardScaler(),
                                    SVC(C=self.C, gamma=self.gamma, probability=True))
        self._model.fit(x, np.asarray(labels, dtype=int))
        return self

    def predict_live_prob(self, image_rgb: np.ndarray) -> float:
        if self._model is None:
            raise RuntimeError("Model is not trained/loaded. Run train_liveness.py first.")
        x = self.features(image_rgb).reshape(1, -1)
        classes = list(self._model.classes_)
        return float(self._model.predict_proba(x)[0][classes.index(1)])

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump({"model": self._model, "C": self.C, "gamma": self.gamma,
                         "lbp_points": self.lbp_points, "lbp_radius": self.lbp_radius}, fh)

    @classmethod
    def load(cls, path: str | Path) -> "ClassicalLivenessSVM":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Classical liveness model not found at {path}. Train it with:\n"
                "  python train_liveness.py --model classical")
        with open(path, "rb") as fh:
            blob = pickle.load(fh)
        obj = cls(blob["C"], blob["gamma"], blob["lbp_points"], blob["lbp_radius"])
        obj._model = blob["model"]
        return obj


def fft_live_prob(image_rgb: np.ndarray) -> float:
    """FFT moire cue expressed as P(live): strong moire (recapture) -> low live prob."""
    return 1.0 - fft_moire_score(image_rgb)


def fuse_live_scores(scores: dict[str, float], weights: dict[str, float]) -> float:
    """Weighted score-level fusion over whichever cues are available.

    Weights come from config; they are re-normalised over the cues present so
    the demo still works when, e.g., the CNN model has not been trained yet.
    """
    available = {k: v for k, v in scores.items() if k in weights}
    if not available:
        raise ValueError("No liveness cue available to fuse.")
    total_w = sum(weights[k] for k in available)
    if total_w <= 0:
        raise ValueError("Fusion weights for available cues sum to zero.")
    return float(sum(weights[k] * v for k, v in available.items()) / total_w)
