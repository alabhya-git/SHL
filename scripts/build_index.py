"""Rebuild the embedded Chroma index from data/shl_product_catalog.json.

Requires OPENAI_API_KEY and OPENAI_BASE_URL. Usage: python scripts/build_index.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import chromadb
import httpx
from chromadb.config import Settings

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config  # noqa: E402
from app.catalog import load_catalog  # noqa: E402


def _embed(client: httpx.Client, docs: list[str]) -> list[list[float]]:
    """Embed in batches; a gateway 403 on a batch is bisected to isolate the offending record."""
    if not docs:
        return []
    r = client.post(
        f"{config.base_url()}/embeddings",
        headers={"Authorization": f"Bearer {config.api_key()}"},
        json={"model": config.EMBED_MODEL, "input": docs, "dimensions": config.EMBED_DIM},
    )
    if r.status_code == 403 and len(docs) > 1:
        mid = len(docs) // 2
        return _embed(client, docs[:mid]) + _embed(client, docs[mid:])
    if r.status_code == 403:
        raise RuntimeError(f"gateway rejected document: {docs[0][:80]!r}")
    r.raise_for_status()
    return [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]


def main() -> None:
    catalog = load_catalog()
    docs = [p.embed_text() for p in catalog.products]
    with httpx.Client(timeout=120) as client:
        vectors = _embed(client, docs)
    if config.INDEX_DIR.exists():
        shutil.rmtree(config.INDEX_DIR)
    client = chromadb.PersistentClient(path=str(config.INDEX_DIR), settings=Settings(anonymized_telemetry=False))
    col = client.create_collection(
        config.COLLECTION,
        metadata={"embedding_model": config.EMBED_MODEL, "embedding_dimensions": config.EMBED_DIM, "hnsw:space": "cosine"},
        embedding_function=None,
    )
    col.add(
        ids=[str(p.pid) for p in catalog.products], embeddings=vectors, documents=docs,
        metadatas=[{"name": p.name, "url": p.url, "test_type": p.test_type} for p in catalog.products],
    )
    print(f"indexed {col.count()} records into {config.INDEX_DIR}")


if __name__ == "__main__":
    main()
