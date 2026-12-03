"""F2 — 5-point landmark alignment via a similarity transform.

Uses the standard ArcFace reference template for a 112x112 crop. The
``--no-align`` ablation simply skips the warp (centre crop / resize instead).
"""
from __future__ import annotations

import numpy as np

# ArcFace 5-point template for 112x112 output (eyes, nose, mouth corners).
ARCFACE_TEMPLATE_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float64)


def estimate_similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (Umeyama) mapping src -> dst points.

    Returns a 2x3 affine matrix usable with ``cv2.warpAffine``.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.shape[1] != 2:
        raise ValueError("src and dst must both be (N, 2) with the same N.")
    n = src.shape[0]
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    cov = (dst_c.T @ src_c) / n
    u, d, vt = np.linalg.svd(cov)
    s = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[1, 1] = -1
    r = u @ s @ vt
    var_src = float(np.sum(src_c ** 2) / n)
    scale = float(np.sum(d * np.diag(s)) / var_src) if var_src > 0 else 1.0
    t = dst_mean - scale * (r @ src_mean)
    m = np.zeros((2, 3), dtype=np.float64)
    m[:, :2] = scale * r
    m[:, 2] = t
    return m


def align_face(image: np.ndarray, landmarks5: np.ndarray, output_size: int = 112,
               enabled: bool = True) -> np.ndarray:
    """Warp ``image`` so the 5 landmarks land on the ArcFace template.

    If ``enabled`` is False (the F2 ablation), returns a plain resize instead.
    Requires OpenCV for the warp; raises a clear error if it is unavailable.
    """
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("OpenCV is required for alignment: pip install -r requirements.txt") from exc
    if not enabled:
        return cv2.resize(image, (output_size, output_size))
    template = ARCFACE_TEMPLATE_112 * (output_size / 112.0)
    matrix = estimate_similarity_transform(np.asarray(landmarks5, dtype=np.float64), template)
    return cv2.warpAffine(image, matrix, (output_size, output_size), borderValue=0.0)
