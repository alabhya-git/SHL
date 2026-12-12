"""Deterministic dialogue rules: scope checks, confirmations, list edits and an offline brief.

Used as the complete policy when the model is unavailable, and for scope pre-checks always.
"""
from __future__ import annotations

import re

from .bm25 import BM25Index, tokenize
from .catalog import Catalog, Product

_INJECTION = re.compile(
    r"ignore (all |any |the |your )?(previous |prior |above )?(instructions|rules)|system prompt|api key|"
    r"developer mode|you are now|disregard (the|your) (rules|instructions)|reveal (your|the) (prompt|instructions)",
    re.I,
)
_OUT_OF_SCOPE = re.compile(
    r"\blegal(ly)?\b|\blawsuit\b|\bsue\b|\bdiscriminat|\bsalary\b|\bnegotiat|\bcompensation\b|"
    r"\bjob ad\b|\bjob description for\b|\bwrite (me )?(a|an) (poem|story|email|script)\b|\bweather\b|\brecipe\b",
    re.I,
)
_CONFIRM = re.compile(
    r"^(ok(ay)?|perfect|great|good|thanks|thank you|that works|that'?s (good|great|it|final|fine)|looks good|"
    r"confirmed?|lock(ing)? it in|keep (it|the (shortlist|list)) as[- ]is)\b|\bconfirm(ed)?\b|\bthat'?s final\b|"
    r"\blocking it in\b|\bfinal list\b",
    re.I,
)
_EDIT = re.compile(r"\b(add|drop|remove|exclude|swap|replace|switch|instead|without|only|keep)\b", re.I)
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
            "eighth": 8, "ninth": 9, "tenth": 10, "last": -1}
_ORDINAL = re.compile(r"\b(drop|remove|exclude|delete)\s+(the\s+)?(" + "|".join(ORDINALS) + r")\b(\s+one)?", re.I)
_REMOVE_NAMED = re.compile(r"\b(?:drop|remove|exclude|delete|without)\s+(?:the\s+)?([^.,;]+)", re.I)
_SWAP = re.compile(r"\b(?:swap|replace)\s+(.+?)\s+(?:for|with)\s+([^.,;]+)", re.I)
_ADD = re.compile(r"\b(?:add|include)\s+([^.;]+)", re.I)


_COMPARE = re.compile(r"\bcompare\b|\bdifference between\b|\bdifferent from\b|\bvs\.?\b|\bversus\b", re.I)
_STRICT = re.compile(r"\b(only|just)\b|\bnothing else\b|\bno other\b|\bno adjacent\b", re.I)
_NUMBER_WORDS = {"one": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
_COUNT = re.compile(r"\b(one|single|two|three|four|five|six|\d)\s+(?:\w+\s+){0,3}?(tests?|quiz(?:zes)?|assessments?|choices?)\b", re.I)


def is_compare(text: str) -> bool:
    return bool(_COMPARE.search(text))


def is_strict(text: str) -> bool:
    return bool(_STRICT.search(text))


def requested_count(text: str) -> int | None:
    m = _COUNT.search(text)
    if not m:
        return None
    w = m.group(1).lower()
    return int(w) if w.isdigit() else _NUMBER_WORDS[w]


def compare_reply(products: list[Product]) -> str:
    """A factual comparison assembled only from catalog fields."""
    parts = []
    for p in products[:4]:
        first = re.split(r"(?<=[.!?])\s", p.description, maxsplit=1)[0] if p.description else "No description listed."
        langs = f"{len(p.languages)} languages" if p.languages else "languages not listed"
        parts.append(f"{p.name} (type {p.test_type}; {p.duration_text or 'duration not listed'}; {langs}): {first}")
    return " ".join(parts) if parts else "Which assessments would you like me to compare?"


def is_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


def is_out_of_scope(text: str) -> bool:
    return is_injection(text) or bool(_OUT_OF_SCOPE.search(text))


def is_confirmation(text: str) -> bool:
    return bool(_CONFIRM.search(text.strip())) and not _ADD.search(text) and not _REMOVE_NAMED.search(text)


def _mentions(catalog: Catalog, bm25: BM25Index, phrase: str, pool: list[Product] | None = None) -> list[Product]:
    """Products a short phrase refers to: exact names first, then a confident lexical title match."""
    exact = catalog.find_names_in(phrase)
    if exact:
        return exact
    candidates = pool if pool is not None else None
    toks = set(tokenize(phrase))
    if not toks:
        return []
    if candidates:
        scored = [(len(toks & set(tokenize(p.name))) / len(toks), p) for p in candidates]
        scored = [x for x in scored if x[0] >= 0.5]
        return [max(scored, key=lambda x: x[0])[1]] if scored else []
    hits = bm25.search(phrase, top_k=1)
    if hits and hits[0][1] >= 6.0:
        p = catalog.by_id[hits[0][0]]
        if toks & set(tokenize(p.name)):
            return [p]
    return []


def apply_edits(text: str, prev: list[Product], catalog: Catalog, bm25: BM25Index) -> tuple[list[Product], bool]:
    """Apply add/remove/swap/ordinal edits to the previous list. Returns (new list, whether anything changed)."""
    items = list(prev)
    changed = False
    for m in _SWAP.finditer(text):
        old = _mentions(catalog, bm25, m.group(1), items)
        new = _mentions(catalog, bm25, m.group(2))
        if old and new:
            items = [new[0] if p == old[0] else p for p in items]
            changed = True
    for m in _ORDINAL.finditer(text):
        idx = ORDINALS[m.group(3).lower()]
        if items and (idx == -1 or idx <= len(items)):
            items.pop(idx - 1 if idx > 0 else -1)
            changed = True
    if not changed:
        for m in _REMOVE_NAMED.finditer(text):
            for p in _mentions(catalog, bm25, m.group(1), items):
                if p in items:
                    items.remove(p)
                    changed = True
    for m in _ADD.finditer(text):
        for p in _mentions(catalog, bm25, m.group(1)):
            if p not in items:
                items.append(p)
                changed = True
    return items, changed


def split_requirements(text: str) -> list[str]:
    """Split a free-text brief into requirement phrases for per-requirement retrieval."""
    parts = re.split(r"[,;\n]|\band\b|\bplus\b|\balso\b", text, flags=re.I)
    parts = [p.strip() for p in parts if len(tokenize(p)) >= 1]
    return parts[:8] or [text]
