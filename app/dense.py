"""Semantic retrieval over the committed embedded-Chroma index (vectors passed explicitly)."""
from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any

from . import config

log = logging.getLogger("shl.dense")


class DenseIndex:
    def __init__(self) -> None:
        self.collection: Any = None
        try:
            import chromadb
            from chromadb.config import Settings

            if config.INDEX_DIR.exists():
                # Chroma writes to its directory when opened; work on a private copy so the committed,
                # reproducible index is never mutated (and a read-only filesystem still works).
                work = Path(tempfile.mkdtemp(prefix="shl-chroma-")) / "chroma"
                shutil.copytree(config.INDEX_DIR, work)
                client = chromadb.PersistentClient(path=str(work), settings=Settings(anonymized_telemetry=False))
                self.collection = client.get_collection(config.COLLECTION)
                log.info("dense index loaded: %d records", self.collection.count())
        except Exception as exc:  # index is optional: BM25 keeps working
            log.warning("dense index unavailable: %s", exc)
            self.collection = None

    @property
    def available(self) -> bool:
        return self.collection is not None

    def search(self, vectors: list[list[float]], top_k: int = 40) -> list[list[tuple[int, float]]]:
        if not self.available:
            return [[] for _ in vectors]
        res = self.collection.query(query_embeddings=vectors, n_results=top_k, include=["distances"])
        out: list[list[tuple[int, float]]] = []
        for ids, dists in zip(res["ids"], res["distances"]):
            out.append([(int(i), 1.0 - float(d)) for i, d in zip(ids, dists)])
        return out
