"""F5 privacy by design — encrypted embedding store.

Only Fernet-encrypted embeddings are stored, keyed by a person ID chosen at
enrolment. Raw images are never stored. The key comes from the environment
or a key file outside git (see config.fernet_key). ``delete`` removes a
person's data completely ("delete my data").
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class EncryptedEmbeddingStore:
    """JSON file of {person_id: encrypted-embedding token}."""

    def __init__(self, store_path: str | Path, key: bytes | None = None,
                 create_key: bool = False, key_file: str | Path = "data_private/fernet.key"):
        try:
            from cryptography.fernet import Fernet
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("cryptography is required: pip install -r requirements.txt") from exc
        self._Fernet = Fernet
        self.store_path = Path(store_path)
        if key is None:
            key_path = Path(key_file)
            if key_path.exists():
                key = key_path.read_bytes().strip()
            elif create_key:
                key = Fernet.generate_key()
                key_path.parent.mkdir(parents=True, exist_ok=True)
                key_path.write_bytes(key)
            else:
                raise FileNotFoundError(
                    f"No encryption key. Set EMBEDDING_KEY or create {key_path} "
                    "(EncryptedEmbeddingStore(..., create_key=True)). Never commit the key.")
        self._fernet = Fernet(key)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, str] = {}
        if self.store_path.exists():
            self._data = json.loads(self.store_path.read_text(encoding="utf-8"))

    # -- persistence -------------------------------------------------------
    def _save(self) -> None:
        self.store_path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")

    # -- CRUD ---------------------------------------------------------------
    def enroll(self, person_id: str, embedding: np.ndarray) -> None:
        """Store an encrypted, L2-normalised embedding under ``person_id``."""
        vec = np.asarray(embedding, dtype=np.float32).ravel()
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        token = self._fernet.encrypt(vec.tobytes()).decode()
        self._data[person_id] = token
        self._save()

    def get(self, person_id: str) -> np.ndarray | None:
        token = self._data.get(person_id)
        if token is None:
            return None
        return np.frombuffer(self._fernet.decrypt(token.encode()), dtype=np.float32).copy()

    def all_embeddings(self) -> dict[str, np.ndarray]:
        return {pid: self.get(pid) for pid in self._data}  # type: ignore[misc]

    def delete(self, person_id: str) -> bool:
        """'Delete my data': remove the person's embedding entirely."""
        if person_id in self._data:
            del self._data[person_id]
            self._save()
            return True
        return False

    def list_ids(self) -> list[str]:
        return sorted(self._data)

    # -- matching ------------------------------------------------------------
    def verify(self, embedding: np.ndarray, threshold: float) -> tuple[str | None, float]:
        """Best-matching ID and its cosine similarity; ID is None below threshold."""
        from .metrics import cosine_similarity

        best_id, best_score = None, -1.0
        for pid, stored in self.all_embeddings().items():
            score = cosine_similarity(embedding, stored)
            if score > best_score:
                best_id, best_score = pid, score
        if best_id is not None and best_score >= threshold:
            return best_id, best_score
        return None, best_score
