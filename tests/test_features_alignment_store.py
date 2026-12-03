"""Smoke tests: LBP feature shape, alignment transform, encrypted store."""
import numpy as np
import pytest

from src.alignment import ARCFACE_TEMPLATE_112, estimate_similarity_transform
from src.lbp_features import (UNIFORM_BINS, extract_lbp_features, fft_moire_score,
                              lbp_histogram)


def _synthetic_face_like(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    img[20:40, 20:40] = (img[20:40, 20:40].astype(int) + 60).clip(0, 255).astype(np.uint8)
    return img


def test_lbp_feature_shape():
    feats = extract_lbp_features(_synthetic_face_like())
    assert feats.shape == (6 * UNIFORM_BINS,)
    assert np.isfinite(feats).all()
    # Each channel histogram is normalised.
    for i in range(6):
        assert feats[i * UNIFORM_BINS:(i + 1) * UNIFORM_BINS].sum() == pytest.approx(1.0)


def test_lbp_histogram_single_channel():
    hist = lbp_histogram(np.random.default_rng(1).random((32, 32)) * 255)
    assert hist.shape == (UNIFORM_BINS,)
    assert hist.sum() == pytest.approx(1.0)


def test_fft_moire_score_range():
    score = fft_moire_score(_synthetic_face_like())
    assert 0.0 <= score <= 1.0


def test_alignment_transform_recovers_template():
    # A known similarity transform applied to the template must be recovered.
    rng = np.random.default_rng(2)
    src = ARCFACE_TEMPLATE_112 + rng.normal(0, 0.5, ARCFACE_TEMPLATE_112.shape)
    m_true = np.array([[1.1, 0.1, 5.0], [-0.1, 1.1, -3.0]])
    dst = src @ m_true[:, :2].T + m_true[:, 2]
    est = estimate_similarity_transform(src, dst)
    recovered = src @ est[:, :2].T + est[:, 2]
    assert np.abs(recovered - dst).max() < 2.0  # noisy points: close, not exact


def test_alignment_identity_when_points_equal():
    m = estimate_similarity_transform(ARCFACE_TEMPLATE_112, ARCFACE_TEMPLATE_112)
    pts = ARCFACE_TEMPLATE_112 @ m[:, :2].T + m[:, 2]
    assert np.abs(pts - ARCFACE_TEMPLATE_112).max() < 1e-6


def test_encrypted_store_roundtrip_and_delete(tmp_path):
    from src.embedding_store import EncryptedEmbeddingStore

    store = EncryptedEmbeddingStore(tmp_path / "store.json", create_key=True,
                                    key_file=tmp_path / "key.key")
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = 1.0
    store.enroll("person_a", vec)
    got = store.get("person_a")
    assert got is not None and np.allclose(got, vec, atol=1e-6)
    pid, score = store.verify(vec, threshold=0.5)
    assert pid == "person_a" and score == pytest.approx(1.0, abs=1e-5)
    # Raw file must not contain the plain embedding bytes.
    assert vec.tobytes() not in (tmp_path / "store.json").read_bytes()
    assert store.delete("person_a") is True
    assert store.get("person_a") is None
    assert store.list_ids() == []
