"""F4(a) classical cue — LBP histograms in HSV + YCbCr, plus an FFT moire cue.

Implemented in pure NumPy (no scikit-image dependency) so the feature code is
unit-testable anywhere. Colour conversion follows the standard BT.601 /
OpenCV-compatible formulas.
"""
from __future__ import annotations

import numpy as np

UNIFORM_BINS = 59  # 58 uniform patterns + 1 bin for all non-uniform patterns


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Convert an (H, W, 3) uint8 RGB image to float HSV with H in [0, 360), S/V in [0, 1]."""
    x = rgb.astype(np.float64) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(axis=2), x.min(axis=2)
    diff = mx - mn
    v = mx
    s = np.where(mx == 0, 0.0, diff / np.maximum(mx, 1e-12))
    h = np.zeros_like(mx)
    nz = diff > 1e-12
    idx = nz & (mx == r)
    h[idx] = (60 * ((g - b)[idx] / diff[idx]) + 360) % 360
    idx = nz & (mx == g)
    h[idx] = 60 * ((b - r)[idx] / diff[idx]) + 120
    idx = nz & (mx == b)
    h[idx] = 60 * ((r - g)[idx] / diff[idx]) + 240
    return np.stack([h, s, v], axis=2)


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """Convert an (H, W, 3) uint8 RGB image to float YCbCr (BT.601, full range)."""
    x = rgb.astype(np.float64)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.stack([y, cb, cr], axis=2)


def lbp_codes(gray: np.ndarray, points: int = 8, radius: int = 1) -> np.ndarray:
    """Local Binary Pattern codes for a 2-D float array (border pixels are dropped)."""
    if points != 8:
        raise ValueError("This implementation supports 8 neighbours (the configured default).")
    g = np.asarray(gray, dtype=np.float64)
    r = int(radius)
    centre = g[r:-r, r:-r]
    codes = np.zeros(centre.shape, dtype=np.uint8)
    neighbours = [(-r, -r), (-r, 0), (-r, r), (0, r), (r, r), (r, 0), (r, -r), (0, -r)]
    for i, (dy, dx) in enumerate(neighbours):
        nb = g[r + dy: r + dy + centre.shape[0], r + dx: r + dx + centre.shape[1]]
        codes |= ((nb >= centre).astype(np.uint8) << i)
    return codes


def uniform_lbp_histogram(codes: np.ndarray) -> np.ndarray:
    """59-bin uniform-LBP histogram (normalised to sum 1)."""
    codes = np.asarray(codes, dtype=np.uint8)
    bits = np.stack([(codes >> i) & 1 for i in range(8)], axis=-1)
    transitions = np.sum(np.abs(np.diff(np.concatenate([bits, bits[..., :1]], axis=-1), axis=-1)), axis=-1)
    popcount = bits.sum(axis=-1)
    labels = np.where(transitions <= 2, popcount, 58)
    hist, _ = np.histogram(labels, bins=np.arange(UNIFORM_BINS + 1), range=(0, UNIFORM_BINS))
    hist = hist.astype(np.float64)
    total = hist.sum()
    return hist / total if total > 0 else hist


def lbp_histogram(channel: np.ndarray, points: int = 8, radius: int = 1) -> np.ndarray:
    """Normalised uniform-LBP histogram of one single-channel image."""
    return uniform_lbp_histogram(lbp_codes(channel, points, radius))


def extract_lbp_features(image_rgb: np.ndarray, points: int = 8, radius: int = 1) -> np.ndarray:
    """354-dim feature: LBP histogram of every HSV and YCbCr channel (6 x 59)."""
    img = np.asarray(image_rgb)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) RGB image, got shape {img.shape}")
    hsv = rgb_to_hsv(img)
    ycbcr = rgb_to_ycbcr(img)
    feats = []
    for space in (hsv, ycbcr):
        for ch in range(3):
            feats.append(lbp_histogram(space[..., ch], points, radius))
    return np.concatenate(feats)


def fft_moire_score(image_rgb: np.ndarray) -> float:
    """Optional F4 frequency cue in [0, 1]: high-frequency energy ratio of the FFT.

    Print/screen recapture leaves periodic moire peaks, raising high-frequency
    energy. Higher score = more high-frequency content = more spoof-like, so
    callers should treat (1 - score) as the 'live' cue when fusing.
    """
    img = np.asarray(image_rgb)
    gray = img.astype(np.float64).mean(axis=2) if img.ndim == 3 else img.astype(np.float64)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean())))
    h, w = spectrum.shape
    cy, cx = h // 2, w // 2
    radius = max(1, min(h, w) // 8)
    yy, xx = np.ogrid[:h, :w]
    low = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
    total = spectrum.sum()
    if total <= 0:
        return 0.0
    high_ratio = float(spectrum[~low].sum() / total)
    return float(np.clip(high_ratio, 0.0, 1.0))
