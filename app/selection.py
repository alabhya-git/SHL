"""Requirement-aware set selection (xQuAD-style coverage) with deterministic eligibility.

score(p, r) blends retrieval evidence (fused rank of p for requirement r) with the model's
per-requirement relevance ranking. Greedy selection maximises
    gain(p | S) = sum_r w_r * score(p, r) * prod_{q in S} (1 - score(q, r))
so a product is valuable when it covers a requirement that the current set does not yet cover.
Requirements are processed in priority tiers, so every critical need is covered before any
optional one, which keeps critical items inside the first five positions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .catalog import Catalog, Product
from .constraints import Constraints, violation

PRIORITY_WEIGHT = {"critical": 1.0, "important": 0.6, "optional": 0.3}
TIERS = ("critical", "important", "optional")


@dataclass
class Requirement:
    need: str
    query: str
    priority: str = "important"
    kind: str = "skill"
    candidates: list[int] = field(default_factory=list)   # fused retrieval order
    model_rank: list[int] | None = None   # None = unavailable, [] = no valid match

    def score(self, pid: int) -> float:
        retr = 0.0
        if pid in self.candidates:
            retr = 1.0 / (1.0 + 0.35 * self.candidates.index(pid))
        if self.model_rank is None:
            return retr
        if pid not in self.model_rank:
            return 0.0
        llm = 1.0 / (1.0 + 0.6 * self.model_rank.index(pid)) if pid in self.model_rank else 0.0
        return 0.65 * llm + 0.35 * retr * (1.0 if llm else 0.4)


@dataclass
class Selection:
    items: list[Product]
    rejected: dict[int, str]
    covered: dict[str, int | None]


def select(
    catalog: Catalog,
    requirements: list[Requirement],
    constraints: Constraints,
    protected: list[Product] = (),
    count: int | None = None,
    max_items: int = 7,
    min_gain: float = 0.12,
) -> Selection:
    rejected: dict[int, str] = {}
    chosen: list[Product] = []
    total = 0

    def eligible(p: Product) -> bool:
        reason = violation(p, constraints)
        if reason is None and constraints.max_total is not None and p.duration_min is not None:
            if total + p.duration_min > constraints.max_total:
                reason = "over total time budget"
        if reason is None and constraints.max_total is not None and p.duration_min is None:
            reason = "duration unknown under a total budget"
        if reason:
            rejected[p.pid] = reason
        return reason is None

    limit = min(count or max_items, 10)
    for p in protected:
        if len(chosen) < limit and p not in chosen and eligible(p):
            chosen.append(p)
            total += p.duration_min or 0

    residual = {id(r): 1.0 for r in requirements}
    for p in chosen:
        for r in requirements:
            residual[id(r)] *= 1.0 - r.score(p.pid)

    for tier in TIERS:
        tier_reqs = [r for r in requirements if r.priority == tier]
        if not tier_reqs:
            continue
        pool = list(dict.fromkeys(pid for r in tier_reqs for pid in ((r.model_rank or []) + r.candidates)))
        while len(chosen) < limit:
            best, best_gain = None, 0.0
            for pid in pool:
                p = catalog.by_id[pid]
                if p in chosen:
                    continue
                gain = sum(PRIORITY_WEIGHT[r.priority] * r.score(pid) * residual[id(r)] for r in tier_reqs)
                if any(q.family == p.family for q in chosen):
                    gain *= 0.35  # near-duplicate variant of an already chosen product
                if gain > best_gain and eligible(p):
                    best, best_gain = p, gain
            if best is None or best_gain < min_gain * PRIORITY_WEIGHT[tier]:
                break
            chosen.append(best)
            total += best.duration_min or 0
            for r in requirements:
                residual[id(r)] *= 1.0 - r.score(best.pid)

    covered = {}
    for r in requirements:
        hit = next((p.pid for p in chosen if r.score(p.pid) >= 0.3), None)
        covered[r.need] = hit
    return Selection(chosen, rejected, covered)
