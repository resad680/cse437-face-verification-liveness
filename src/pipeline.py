"""End-to-end kiosk pipeline (F5): detection -> alignment -> liveness -> verification.

Attendance logging follows the brief's privacy rule: the CSV contains only
person ID, timestamp and scores — never images or embeddings.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .alignment import align_face
from .detection import FaceBox, YuNetDetector, crop_face
from .liveness import fft_live_prob, fuse_live_scores


class KioskPipeline:
    """Wires the stages together; every heavy component is optional/lazy so the
    demo can run with whichever models have actually been trained/downloaded."""

    def __init__(self, cfg: dict, detector=None, embedder=None, svm=None, cnn=None,
                 store=None) -> None:
        self.cfg = cfg
        det_cfg = cfg.get("detection", {})
        self.detector = detector or YuNetDetector(
            cfg["paths"]["yunet_model"],
            score_threshold=det_cfg.get("yunet_score_threshold", 0.9),
            nms_threshold=det_cfg.get("yunet_nms_threshold", 0.3),
            top_k=det_cfg.get("yunet_top_k", 5000))
        self.embedder = embedder      # ArcFaceEmbedder or None
        self.svm = svm                # ClassicalLivenessSVM or None
        self.cnn = cnn                # CNNLivePredictor or None
        self.store = store            # EncryptedEmbeddingStore or None
        self.align_enabled = cfg.get("alignment", {}).get("enabled", True)
        self.align_size = cfg.get("alignment", {}).get("output_size", 112)
        self.live_threshold = cfg.get("liveness", {}).get("decision_threshold", 0.5)
        self.fusion_weights = cfg.get("liveness", {}).get("fusion", {})
        self.verify_threshold = cfg.get("verification", {}).get("demo_fallback_threshold", 0.35)

    # -- stages ---------------------------------------------------------------
    def detect(self, image_bgr: np.ndarray) -> list[FaceBox]:
        return self.detector.detect(image_bgr)

    def aligned_face(self, image_bgr: np.ndarray, box: FaceBox) -> np.ndarray:
        if box.landmarks5 is not None:
            return align_face(image_bgr, box.landmarks5, self.align_size, self.align_enabled)
        crop = crop_face(image_bgr, box)
        import cv2
        return cv2.resize(crop, (self.align_size, self.align_size))

    def liveness_scores(self, face_rgb: np.ndarray) -> dict[str, float]:
        scores: dict[str, float] = {"fft_moire": fft_live_prob(face_rgb)}
        if self.svm is not None:
            scores["classical_svm"] = self.svm.predict_live_prob(face_rgb)
        if self.cnn is not None:
            scores["cnn"] = self.cnn.predict_live_prob(face_rgb)
        return scores

    def process_bgr(self, image_bgr: np.ndarray) -> dict:
        """Run the full pipeline on one BGR image. Returns a result dict (no image data stored)."""
        import cv2

        faces = self.detect(image_bgr)
        if not faces:
            return {"status": "no_face", "face_box": None}
        box = max(faces, key=lambda f: f.w * f.h)
        aligned = self.aligned_face(image_bgr, box)
        face_rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
        cue_scores = self.liveness_scores(face_rgb)
        live_prob = fuse_live_scores(cue_scores, self.fusion_weights)
        result = {"status": "spoof_rejected" if live_prob < self.live_threshold else "live",
                  "liveness_score": live_prob, "liveness_cues": cue_scores,
                  "face_box": box.box,
                  "person_id": None, "verification_score": None}
        if live_prob < self.live_threshold:
            return result
        if self.embedder is not None and self.store is not None:
            emb = self.embedder.embed(aligned)
            pid, score = self.store.verify(emb, self.verify_threshold)
            result["person_id"] = pid
            result["verification_score"] = score
            result["status"] = "verified" if pid else "unknown_rejected"
        return result

    # -- attendance --------------------------------------------------------------
    def log_attendance(self, result: dict, csv_path: str | Path) -> None:
        """Append one attendance row: ID + timestamp + scores only (F5/C14)."""
        path = Path(csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if new_file:
                writer.writerow(["person_id", "timestamp_utc", "status",
                                 "liveness_score", "verification_score"])
            writer.writerow([
                result.get("person_id") or "",
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                result.get("status", ""),
                "" if result.get("liveness_score") is None else f"{result['liveness_score']:.4f}",
                "" if result.get("verification_score") is None else f"{result['verification_score']:.4f}",
            ])
