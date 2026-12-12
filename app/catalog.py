"""Catalog loading and canonical product identity."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from .config import CATALOG_PATH

TYPE_CODES = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}
_DURATION_RE = re.compile(r"(\d+)")


@dataclass(frozen=True)
class Product:
    pid: int
    entity_id: int
    name: str
    url: str
    description: str
    keys: tuple[str, ...]
    job_levels: tuple[str, ...]
    languages: tuple[str, ...]
    duration_min: int | None
    duration_text: str
    remote: bool
    adaptive: bool
    test_type: str = field(default="")

    @property
    def is_report(self) -> bool:
        return "report" in self.name.lower()

    @property
    def family(self) -> str:
        """Variant-insensitive family key: drops parentheticals, versions and 'New' markers."""
        base = re.sub(r"\([^)]*\)", " ", self.name.lower())
        base = re.sub(r"\b(new|v?\d+(\.\d+)*)\b", " ", base)
        return " ".join(re.findall(r"[a-z+#]+", base))

    def compact(self) -> str:
        dur = f"{self.duration_min}m" if self.duration_min else "-"
        return f"{self.pid}|{self.name}|{self.test_type}|{dur}"

    def card(self, desc_chars: int = 260) -> str:
        langs = ", ".join(self.languages[:4]) + (f" +{len(self.languages) - 4}" if len(self.languages) > 4 else "")
        levels = ", ".join(self.job_levels[:5])
        return (
            f"[{self.pid}] {self.name} | type {self.test_type} | duration {self.duration_text or 'n/a'} | "
            f"levels: {levels or 'n/a'} | languages: {langs or 'n/a'}\n    {self.description[:desc_chars]}"
        )

    def embed_text(self) -> str:
        return (
            f"{self.name}. Test types: {', '.join(self.keys)}. "
            f"Job levels: {', '.join(self.job_levels)}. {self.description}"
        )


def _parse_duration(raw: str) -> int | None:
    m = _DURATION_RE.search(raw or "")
    return (int(m.group(1)) or None) if m else None


@dataclass
class Catalog:
    products: list[Product]

    def __post_init__(self) -> None:
        self.by_id = {p.pid: p for p in self.products}
        self.by_url = {p.url: p for p in self.products}
        self.by_name = {p.name.lower(): p for p in self.products}

    def __len__(self) -> int:
        return len(self.products)

    def resolve(self, ref: str | int) -> Product | None:
        """Resolve a model- or user-supplied reference (id, exact name, URL, or close name) to a product."""
        if isinstance(ref, int) or (isinstance(ref, str) and ref.strip().isdigit()):
            return self.by_id.get(int(ref))
        key = str(ref).strip().lower()
        if not key:
            return None
        if key in self.by_name:
            return self.by_name[key]
        if key.rstrip("/") + "/" in self.by_url:
            return self.by_url[key.rstrip("/") + "/"]
        q = set(re.findall(r"[a-z0-9+#]+", key))
        best, best_score = None, 0.0
        for p in self.products:
            n = set(re.findall(r"[a-z0-9+#]+", p.name.lower()))
            score = len(q & n) / len(q | n) if q | n else 0.0
            if score > best_score:
                best, best_score = p, score
        return best if best_score >= 0.6 else None

    def find_names_in(self, text: str) -> list[Product]:
        """Exact catalog names mentioned verbatim in a text (longest first, non-overlapping)."""
        low = text.lower()
        hits: list[Product] = []
        for name in sorted(self.by_name, key=len, reverse=True):
            if len(name) >= 4 and name in low:
                hits.append(self.by_name[name])
                low = low.replace(name, " ")
        return hits


@lru_cache(maxsize=1)
def load_catalog() -> Catalog:
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    products: list[Product] = []
    for i, item in enumerate(raw):
        keys = tuple(item.get("keys") or [])
        dur_raw = item.get("duration_raw") or item.get("duration") or ""
        dur = _parse_duration(dur_raw)
        dur_text = f"{dur} minutes" if dur else ("Untimed" if "untimed" in dur_raw.lower() else "")
        products.append(
            Product(
                pid=i,
                entity_id=int(item.get("entity_id") or -1),
                name=item["name"].strip(),
                url=item["link"].strip(),
                description=(item.get("description") or "").strip(),
                keys=keys,
                job_levels=tuple(item.get("job_levels") or []),
                languages=tuple(item.get("languages") or []),
                duration_min=dur,
                duration_text=dur_text,
                remote=item.get("remote") == "yes",
                adaptive=item.get("adaptive") == "yes",
                test_type=", ".join(TYPE_CODES[k] for k in keys if k in TYPE_CODES),
            )
        )
    return Catalog(products)
