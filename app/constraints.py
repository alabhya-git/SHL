"""Hard constraints and the single eligibility check every recommendation path goes through."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .catalog import Product, TYPE_CODES

LANGUAGES = (
    "english", "spanish", "french", "german", "italian", "dutch", "portuguese", "chinese", "japanese",
    "arabic", "turkish", "polish", "russian", "indonesian", "romanian", "korean", "greek", "hungarian",
    "thai", "czech", "slovak", "serbian", "icelandic", "flemish", "latvian", "lithuanian", "estonian",
    "vietnamese", "malay", "finnish", "danish", "swedish", "norwegian",
)
_TYPE_WORDS = {
    "simulation": "S", "personality": "P", "cognitive": "A", "aptitude": "A", "ability": "A",
    "situational": "B", "sjt": "B", "knowledge": "K", "360": "D", "development": "D",
}
_MAX_MIN = re.compile(
    r"(?:under|less than|below|at most|up to|max(?:imum)?(?: of)?|no (?:more|longer) than|within|<=?)\s*(\d{1,3})\s*(?:-?\s*)?(?:min|mins|minutes)\b([^.;]{0,25})",
    re.I,
)
_POST_MIN = re.compile(r"\b(\d{1,3})\s*(?:min|mins|minutes)\s+(total|in total|overall|max(?:imum)?|each|per test|or less)\b", re.I)
_IN_LANG = re.compile(r"\b(?:in|administered in|available in|delivered in)\s+(" + "|".join(LANGUAGES) + r")\b", re.I)
_NO_TYPE = re.compile(r"\b(?:no|without|exclude|excluding|not)\s+(?:any\s+)?(simulations?|personality|cognitive|aptitude|situational|sjt|knowledge)\b", re.I)


@dataclass
class Constraints:
    max_each: int | None = None
    max_total: int | None = None
    language: str = ""
    exclude_types: set[str] = field(default_factory=set)
    exclude_ids: set[int] = field(default_factory=set)

    def merge(self, other: "Constraints") -> "Constraints":
        """Combine two constraint sets, keeping the stricter value of each field."""
        def pick(a, b):
            return b if a is None else a if b is None else min(a, b)
        return Constraints(
            max_each=pick(self.max_each, other.max_each),
            max_total=pick(self.max_total, other.max_total),
            language=self.language or other.language,
            exclude_types=self.exclude_types | other.exclude_types,
            exclude_ids=self.exclude_ids | other.exclude_ids,
        )


def violation(p: Product, c: Constraints) -> str | None:
    """Return why a product is ineligible under the constraints, or None if it is eligible."""
    if p.pid in c.exclude_ids:
        return "excluded by user"
    codes = {TYPE_CODES[k] for k in p.keys if k in TYPE_CODES}
    if codes & c.exclude_types:
        return "excluded test type"
    if c.max_each is not None and (p.duration_min is None or p.duration_min > c.max_each):
        return "duration unknown or over limit"
    if c.language and not any(c.language.lower() in lang.lower() for lang in p.languages):
        return f"not verified in {c.language}"
    return None


def parse_text(text: str) -> Constraints:
    """Deterministic constraint extraction from user text (used by the fallback and as a safety net)."""
    c = Constraints()
    for m in _MAX_MIN.finditer(text):
        minutes, tail = int(m.group(1)), m.group(2).lower()
        if re.match(r"under|less than|below|<(?![=])", m.group(), re.I):
            minutes -= 1
        before = text[max(0, m.start() - 25): m.start()].lower()
        if "total" in tail or "total" in before or "overall" in tail or "altogether" in tail:
            c.max_total = minutes if c.max_total is None else min(c.max_total, minutes)
        else:
            c.max_each = minutes if c.max_each is None else min(c.max_each, minutes)
    for m in _POST_MIN.finditer(text):
        minutes, word = int(m.group(1)), m.group(2).lower()
        if "total" in word or "overall" in word:
            c.max_total = minutes if c.max_total is None else min(c.max_total, minutes)
        else:
            c.max_each = minutes if c.max_each is None else min(c.max_each, minutes)
    m = _IN_LANG.search(text)
    if m:
        c.language = m.group(1).capitalize()
    for m in _NO_TYPE.finditer(text):
        word = m.group(1).lower().rstrip("s")
        code = _TYPE_WORDS.get(word) or _TYPE_WORDS.get(word + "s")
        if code:
            c.exclude_types.add(code)
    return c
