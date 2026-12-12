from dataclasses import replace

from app.catalog import load_catalog
from app.constraints import parse_text, violation
from app.guidance import balance, question
from app.selection import Requirement

cat = load_catalog()


def test_under_is_strict_and_unknown_fails():
    p = cat.by_name["ms excel (new)"]
    assert violation(p, parse_text("under 6 minutes"))
    assert not violation(p, parse_text("at most 6 minutes"))
    assert violation(replace(p, languages=()), parse_text("in French"))


def test_rejected_requirement_has_no_gain():
    req = Requirement("technical", "SQL", candidates=[42])
    assert req.score(42) > 0
    req.model_rank = []
    assert req.score(42) == 0


def test_language_conflict_and_variant_questions():
    assert "hybrid" in question("Administer HIPAA in Spanish", cat, 1)
    assert "variant" in question("Spoken English for call centre", cat, 1)
    assert not question("Spoken English for call centre, UK", cat, 2)


def test_menu_and_scope_limit_complements():
    p = cat.by_name["ms excel (new)"]
    assert balance("Hiring analysts", [p], [p]) == [p]
    assert balance("Hiring analysts, only Excel", [p], cat.products) == [p]
    assert balance("Hiring analysts", [], cat.products) == []


def test_quick_vs_simulation():
    quiz = cat.by_name["ms excel (new)"]
    sim = cat.by_name["microsoft excel 365 (new)"]
    assert balance("quick Excel screen", [sim], [sim, quiz])[0] == quiz
    assert balance("quick Excel simulation", [sim], [sim, quiz])[0] == sim
