"""Stateless conversation memory: render a shortlist into reply text and recover it exactly later.

Each list line carries the catalog URL, so reconstruction is exact by URL. If a URL is absent
(e.g. hand-edited history) we fall back to the longest catalog name that prefixes the line.
"""
from __future__ import annotations

import re

from .catalog import Catalog, Product

_LINE = re.compile(r"^\s*(\d{1,2})[.)]\s+(.+)$", re.M)
_URL = re.compile(r"https?://[^\s<>\"|)]+")


def render(items: list[Product]) -> str:
    lines = []
    for i, p in enumerate(items, 1):
        dur = p.duration_text or "duration n/a"
        lines.append(f"{i}. {p.name} | {p.test_type} | {dur} | {p.url}")
    return "\n".join(lines)


def parse(text: str, catalog: Catalog) -> list[Product]:
    items: list[Product] = []
    names = sorted(catalog.by_name, key=len, reverse=True)
    for _, body in _LINE.findall(text):
        product = None
        for url in _URL.findall(body):
            product = catalog.by_url.get(url.rstrip(".,;")) or product
            if product:
                break
        if product is None:
            low = body.strip().lower()
            for n in names:
                if low.startswith(n) and (len(low) == len(n) or low[len(n)] in " |—-(,"):
                    product = catalog.by_name[n]
                    break
        if product and product not in items:
            items.append(product)
    return items


def previous_shortlist(messages: list, catalog: Catalog) -> list[Product]:
    """Most recent assistant shortlist, or [] if none was shown."""
    for m in reversed(messages):
        if m.role == "assistant":
            items = parse(m.content, catalog)
            if items:
                return items
    return []
