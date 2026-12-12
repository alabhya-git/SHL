"""Per-requirement hybrid retrieval: BM25 + dense, fused per requirement, merged into a protected pool."""
from __future__ import annotations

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
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def score_fusion(scored: list[list[tuple[int, float]]], weights: list[float]) -> list[tuple[int, float]]:
    """Min-max normalised weighted score fusion (CombSUM over normalised scores)."""
    total: dict[int, float] = {}
    for w, hits in zip(weights, scored):
        if not hits:
            continue
        vals = [s for _, s in hits]
        lo, hi = min(vals), max(vals)
        for pid, s in hits:
            total[pid] = total.get(pid, 0.0) + w * ((s - lo) / (hi - lo) if hi > lo else 1.0)
    return sorted(total.items(), key=lambda x: (-x[1], x[0]))


def round_robin(lists: list[list[int]], size: int) -> list[int]:
    """Protected union: take rank-1 of every requirement, then rank-2, ... so no requirement is starved."""
    pool: list[int] = []
    depth = max((len(x) for x in lists), default=0)
    for rank in range(depth):
        for lst in lists:
            if rank < len(lst) and lst[rank] not in pool:
                pool.append(lst[rank])
                if len(pool) >= size:
                    return pool
    return pool


@dataclass
class RetrievalResult:
    pool: list[int]
    per_query: dict[str, list[int]]
    dense_used: bool


class HybridRetriever:
    """Default configuration (RRF, k=60, equal weights) is the one selected by eval/fusion_experiment.py."""

    def __init__(self, catalog: Catalog, bm25: BM25Index, dense: DenseIndex, rrf_k: int = 60,
                 weights: tuple[float, float] = (1.0, 1.0), depth: int = 24) -> None:
        self.catalog, self.bm25, self.dense = catalog, bm25, dense
        self.rrf_k, self.weights, self.depth = rrf_k, list(weights), depth

    async def _dense_hits(self, queries: list[str]) -> list[list[tuple[int, float]]] | None:
        if not self.dense.available:
            return None
        try:
            return self.dense.search(await llm.embed(queries), top_k=self.depth * 2)
        except Exception as exc:
            log.warning("dense retrieval failed, BM25 only: %s", type(exc).__name__)
            return None

    async def retrieve(self, queries: list[str], pool_size: int = 30) -> RetrievalResult:
        queries = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))[:16]
        if not queries:
            return RetrievalResult([], {}, False)
        dense = await self._dense_hits(queries)
        per_query: dict[str, list[int]] = {}
        for i, q in enumerate(queries):
            lex = [pid for pid, _ in self.bm25.search(q, top_k=self.depth * 2)]
            rankings = [lex] + ([[pid for pid, _ in dense[i]]] if dense else [])
            weights = self.weights[: len(rankings)]
            per_query[q] = [pid for pid, _ in rrf(rankings, k=self.rrf_k, weights=weights)][: self.depth]
        pool = round_robin(list(per_query.values()), pool_size)
        return RetrievalResult(pool, per_query, dense is not None)
