"""Field-weighted BM25 (BM25F-style) over the catalog. Pure Python, no network."""
from __future__ import annotations

import math
import re
from collections import Counter

from .catalog import Catalog

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[+#.][a-z0-9+#]*)?")
_STOP = set(
    "a an and are as at be by for from has have in is it of on or that the this to with we our they their "
    "who will can should need needs want looking hiring hire role candidates candidate test tests assessment "
    "assessments what which use you your i me my".split()
)
# Normalise common variants so lexical matching survives paraphrase.
_ALIASES = {
    "js": "javascript", "k8s": "kubernetes", "postgres": "postgresql", "golang": "go",
    "excel": "excel", "ms": "microsoft", "aws": "aws", "c#": "c#", ".net": "net",
    "cognitive": "reasoning", "aptitude": "reasoning", "personality": "personality",
    "sjt": "situational", "judgement": "judgment", "behaviour": "behavior",
}
FIELD_WEIGHTS = {"name": 4.0, "keys": 1.0, "levels": 0.5, "desc": 1.0}


def tokenize(text: str) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    return [_ALIASES.get(t, t) for t in toks if t not in _STOP]


class BM25Index:
    def __init__(self, catalog: Catalog, k1: float = 1.2, b: float = 0.75) -> None:
        self.catalog = catalog
        self.k1, self.b = k1, b
        self.docs: list[Counter[str]] = []
        for p in catalog.products:
            tf: Counter[str] = Counter()
            for fname, text in (
                ("name", p.name), ("keys", " ".join(p.keys)),
                ("levels", " ".join(p.job_levels)), ("desc", p.description),
            ):
                for t in tokenize(text):
                    tf[t] += FIELD_WEIGHTS[fname]
            self.docs.append(tf)
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, top_k: int = 50) -> list[tuple[int, float]]:
        q = set(tokenize(query))
        scores: list[tuple[int, float]] = []
        for pid, (d, ln) in enumerate(zip(self.docs, self.lens)):
            s = 0.0
            for t in q:
                f = d.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            if s > 0:
                scores.append((pid, s))
        scores.sort(key=lambda x: -x[1])
        return scores[:top_k]
