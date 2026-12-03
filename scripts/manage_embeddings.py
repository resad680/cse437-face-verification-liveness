#!/usr/bin/env python3
"""Enrol / verify / delete-my-data CLI for the encrypted embedding store (F5).

    python scripts/manage_embeddings.py enroll --id alice --image alice.jpg
    python scripts/manage_embeddings.py verify --image probe.jpg
    python scripts/manage_embeddings.py delete --id alice     # delete my data
    python scripts/manage_embeddings.py list

Only the encrypted embedding is stored — never the image. Enrolment images
must be of consenting team members only (brief constraint).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402


def _embedding_for_image(cfg: dict, image_path: str):
    import cv2

    from src.alignment import align_face
    from src.detection import YuNetDetector
    from src.verification import ArcFaceEmbedder

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    d = cfg["detection"]
    detector = YuNetDetector(cfg["paths"]["yunet_model"], d["yunet_score_threshold"],
                             d["yunet_nms_threshold"], d["yunet_top_k"])
    faces = detector.detect(img)
    if not faces:
        raise RuntimeError("No face detected in the image.")
    box = max(faces, key=lambda f: f.w * f.h)
    aligned = align_face(img, box.landmarks5, cfg["alignment"]["output_size"],
                         cfg["alignment"]["enabled"]) if box.landmarks5 is not None else img
    return ArcFaceEmbedder(cfg["verification"]["model_name"]).embed(aligned)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("enroll", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--image", required=True)
        if name == "enroll":
            p.add_argument("--id", required=True)
    p = sub.add_parser("delete")
    p.add_argument("--id", required=True)
    sub.add_parser("list")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    from src.embedding_store import EncryptedEmbeddingStore

    store = EncryptedEmbeddingStore(cfg["paths"]["embedding_store"], create_key=True)
    if args.cmd == "enroll":
        store.enroll(args.id, _embedding_for_image(cfg, args.image))
        print(f"Enrolled '{args.id}' (encrypted embedding only; image not stored).")
    elif args.cmd == "verify":
        emb = _embedding_for_image(cfg, args.image)
        pid, score = store.verify(emb, cfg["verification"]["demo_fallback_threshold"])
        print(f"Match: {pid} (score {score:.3f})" if pid else f"No match (best score {score:.3f}).")
    elif args.cmd == "delete":
        print("Deleted." if store.delete(args.id) else f"No data stored for '{args.id}'.")
    elif args.cmd == "list":
        print("\n".join(store.list_ids()) or "(store is empty)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
