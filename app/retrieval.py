"""Per-requirement hybrid retrieval: BM25 + dense, fused with RRF, merged into a protected pool."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from . import llm
from .bm25 import BM25Index
from .catalog import Catalog
from .dense import DenseIndex

log = logging.getLogger("shl.retrieval")


def rrf(rankings: list[list[int]], k: int = 60, weights: list[float] | None = None) -> list[tuple[int, float]]:
    """Weighted reciprocal rank fusion: score(d) = sum_i w_i / (k + rank_i(d))."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    for w, ranking in zip(weights, rankings):
        for rank, pid in enumerate(ranking, start=1):
            scores[pid] = scores.get(pid, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


@dataclass
class RetrievalResult:
    pool: list[int]
    per_query: dict[str, list[int]]
    dense_used: bool


class HybridRetriever:
    def __init__(self, catalog: Catalog, bm25: BM25Index, dense: DenseIndex, rrf_k: int = 60, depth: int = 24) -> None:
        self.catalog, self.bm25, self.dense = catalog, bm25, dense
        self.rrf_k, self.depth = rrf_k, depth

    async def _dense_rankings(self, queries: list[str]) -> list[list[int]] | None:
        if not self.dense.available:
            return None
        try:
            vecs = await llm.embed(queries)
            return [[pid for pid, _ in hits] for hits in self.dense.search(vecs, top_k=self.depth * 2)]
        except Exception as exc:
            log.warning("dense retrieval failed, BM25 only: %s", type(exc).__name__)
            return None

    async def retrieve(self, queries: list[str], pool_size: int = 30) -> RetrievalResult:
        queries = [q.strip() for q in queries if q and q.strip()][:8]
        if not queries:
            return RetrievalResult([], {}, False)
        dense = await self._dense_rankings(queries)
        per_query: dict[str, list[int]] = {}
        for i, q in enumerate(queries):
            lex = [pid for pid, _ in self.bm25.search(q, top_k=self.depth * 2)]
            rankings = [lex] + ([dense[i]] if dense else [])
            per_query[q] = [pid for pid, _ in rrf(rankings, k=self.rrf_k)][: self.depth]
        # Protected union: round-robin by rank so every requirement gets its best hits in the pool.
        pool: list[int] = []
        for rank in range(self.depth):
            for q in queries:
                lst = per_query[q]
                if rank < len(lst) and lst[rank] not in pool:
                    pool.append(lst[rank])
            if len(pool) >= pool_size:
                break
        return RetrievalResult(pool[:pool_size], per_query, dense is not None)
