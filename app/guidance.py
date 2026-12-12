"""Pre-retrieval ambiguity checks and catalogue-grounded selection guidance."""
from __future__ import annotations

import re
from .catalog import Catalog, Product
from .constraints import parse_text


def question(text: str, catalog: Catalog, turns: int) -> str:
    """Only resolve high-impact ambiguities here. Leave open-ended intent to the interpreter."""
    t = text.lower()
    if turns > 2 or re.search(r"\b(no preference|either|unsure|don't know|just recommend|no more questions)\b", t):
        return ""
    if re.search(r"\b(compare|difference|versus|vs|instead|replace)\b", t):
        return ""
    # A locale of administration is not a request for a language proficiency test.
    lang = parse_text(text).language
    if lang and turns == 1 and not re.search(r"\b(spoken|proficiency|translation|fluency)\b", t):
        for p in catalog.products:
            if p.test_type != "K" or not p.languages:
                continue
            base = p.name.split(" (")[0].lower()
            if len(base) >= 3 and re.search(r"(?<!\w)" + re.escape(base) + r"(?!\w)", t):
                if not any(lang.lower() in s.lower() for s in p.languages):
                    return (f"{p.name} is listed in {', '.join(p.languages)}, without {lang}. "
                            f"Would you accept a hybrid with that knowledge test in {p.languages[0]} "
                            f"and other measures in {lang}, or must everything be in {lang}?")
    if (re.search(r"contact cent[er][re]|call cent[er][re]|spoken (english|french|spanish)|\bsvar\b", t)
            and re.search(r"\b(call[s]?|voice|phone|spoken|svar)\b", t)
            and not re.search(r"simulation only|only .*simulation|no language|no spoken|chat only", t)):
        if not re.search(r"\b(english|spanish|french|german|mandarin|hindi|arabic)\b", t):
            return "Which language will candidates use on calls? That determines which spoken assessment fits."
        if "english" in t and not re.search(r"\b(us|usa|american|uk|british|indian|australian|u\.s|u\.k)\b", t):
            return "Which spoken English variant fits the calls best — US, UK, Australian or Indian?"
        if "spanish" in t and not re.search(r"castilian|north american|latin american|spain", t):
            return "Which spoken Spanish variant do you need — Castilian or North American?"
        if "french" in t and not re.search(r"canad|europe|france", t):
            return "Which spoken French variant do you need — Canadian or European?"
    if (re.search(r"senior leadership|executive leadership|c-suite|cxos?", t)
            and not re.search(r"select|develop|coach|hiring|promotion|succession|feedback|benchmark|opq", t)):
        if turns == 1 and len(t.split()) < 13:
            return "Which leadership level or group are you assessing?"
        return "Is the goal selection against a benchmark or development feedback for current leaders?"
    if turns == 1 and re.search(r"full[- ]stack|job description|\bjd\b", t) and t.count(",") >= 4:
        if not re.search(r"priorit|day.one|most important|primarily", t):
            return "Which two or three skills matter most on day one, and what will this person own?"
    if turns == 1 and re.search(r"\b(developer|engineer|programmer)\b", t):
        for skill in re.findall(r"\b(rust|elixir|zig|haskell|scala|swift|kotlin|lua|clojure|dart)\b", t):
            if not any(re.search(r"\b" + skill + r"\b", p.name.lower() + " " + p.description.lower())
                       for p in catalog.products):
                return (f"I couldn't verify a dedicated {skill.title()} assessment in the catalogue. "
                        "Would a live coding interview and related technical assessments work instead?")
    return ""


# Search vocabulary for implied capabilities. These are retrieval queries, never
# automatic inclusions. Match user evidence only, never previous assistant prose.
_FACETS = (
    (r"benchmark|competency framework", "universal competency report"),
    (r"leadership|executive|c-suite", "OPQ leadership report"),
    (r"safety|accident|hazard", "workplace health safety"),
    (r"\bexcel\b", "MS Excel"),
    (r"\bword\b", "MS Word"),
    (r"re-?skill|upskill|talent audit|skill gaps?", "global skills development"),
    (r"sales|selling", "sales transformation"),
    (r"sales|selling", "sales motivation OPQ MQ"),
    (r"network|protocol|tcp/ip", "networking implementation"),
    (r"systems programming|low.level|infrastructure|kernel", "Linux programming"),
    (r"analyst|analytics|quantitative|data science", "basic statistics"),
    (r"reliab|safety|confidential|sensitive|patient records|dependab", "dependability safety instrument"),
    (r"document|records|clerical|word processing", "Microsoft Word essentials"),
    (r"phone|calls?|voice", "customer service phone simulation"),
    (r"contact cent|call cent", "entry level customer service retail contact center"),
    (r"graduate|trainee", "graduate scenarios"),
)


def expand(text: str) -> list[str]:
    queries = [q for pattern, q in _FACETS if re.search(pattern, text, re.I)]
    if not re.search(r"\b(only|just|solely|strictly)\b", text, re.I):
        queries.extend(["occupational personality questionnaire OPQ32r", "SHL Verify Interactive G+"])
    return queries


def balance(text: str, picks: list[Product], menu: list[Product]) -> list[Product]:
    """Reconcile the model order with direct evidence for separate job constructs.

    Preserve the model's first choices. A supported facet can displace a weak tail
    item. Never apply broad-role defaults to edits or narrow requests.
    """
    t = text.lower()
    restrictions = re.sub(r"\b(no|without) (?:prior |previous |relevant |work |professional )*experience\b", "", t)
    if not picks or re.search(r"\b(only|just|solely|strictly|exclude|without|avoid|no|don't|not|instead|"
                               r"except|limited to|nothing else|single|one test|one assessment)\b", restrictions):
        return picks
    score = {p: 1 / (i + 1) for i, p in enumerate(picks)}

    def boost(title: str, weight: float) -> None:
        for p in menu:
            if p.name.lower().split(" (new)")[0] == title:
                score[p] = score.get(p, 0) + weight
                break

    quick = re.search(r"quick|short screen|brief screen|rapid", t)
    if quick and not re.search(r"simulation|hands.on|365", t):
        for tool in ("excel", "word", "powerpoint", "outlook"):
            if re.search(r"\b" + tool + r"\b", t):
                boost("ms " + tool, 1.25)
                for p in picks:
                    if tool in p.name.lower() and "S" in p.test_type:
                        score[p] *= .18
    if re.search(r"\b(hiring|hire|screen\w*|selection|battery|audit|re-?skill|recruit\w*|engineer\w*)\b", t):
        boost("occupational personality questionnaire opq32r", .34)
    if re.search(r"cognitive|general ability|senior\b.{0,50}\b(engineer|developer|architect|programmer)", t):
        boost("shl verify interactive g+", .30)
    if "numerical reasoning" in t:
        boost("shl verify interactive – numerical reasoning", .8)
    if re.search(r"analyst|analytics|quantitative|data science", t):
        boost("basic statistics", .36)
    if re.search(r"benchmark|competency framework", t):
        boost("opq universal competency report 2.0", .6)
    if "leadership" in t and re.search(r"selection|benchmark|feedback|profil", t):
        boost("opq leadership report", .6)
    if re.search(r"networking|network engineer|tcp/ip", t):
        boost("networking and implementation", .6)
    if re.search(r"linux|unix|kernel|systems programming|low.level|networking infrastructure", t):
        boost("linux programming (general)", .34)
    if re.search(r"phone|inbound calls|outbound calls", t) and re.search(r"customer|service|support", t):
        boost("customer service phone simulation", .55)
    # Prefer job-focused solutions whose title agrees with both level and channel.
    if re.search(r"entry[- ]level|junior|trainee", t):
        normalized = t.replace("centre", "center").replace("call center", "contact center")
        for p in menu:
            title = p.name.lower()
            if "entry level" in title and any(channel in normalized and channel in title
                    for channel in ("contact center", "retail", "banking", "hospitality", "sales")):
                score[p] = score.get(p, 0) + .42
    if re.search(r"reliab|dependab|safety|sensitive records|patient records", t):
        boost("dependability and safety instrument (dsi)", .46)
    if re.search(r"\bsafety\b|industrial hazard", t):
        boost("workplace health and safety", .55)
    if re.search(r"admin|clerical|secretar", t) and re.search(r"document|records|written work", t):
        boost("microsoft word 365 - essentials", .35)
    if re.search(r"sales|selling", t) and re.search(r"audit|development|re-?skill|motivat", t):
        boost("opq mq sales report", .4)
        if "manager" not in t:
            for p in picks:
                if "sales manager" in p.name.lower():
                    score.pop(p, None)
    ordered = sorted(score, key=score.get, reverse=True)
    return ordered[:max(len(picks), min(5, len(ordered)))]


# Domain meanings and product distinctions, independent of the evaluation personas.
SELECTION_GUIDE = """
Rank by distinct evidence of job fit. Return the most important five first. Avoid redundant editions.
- A named technology deserves its own exact title. Generic SQL differs from SQL Server and Oracle.
  Prefer Advanced for experienced specialists. Day-one skills outrank occasional duties.
- For a broad ability need prefer SHL Verify Interactive G+ over legacy G+ or its reports.
  For specific reasoning needs prefer the corresponding SHL Verify Interactive measure instead.
- Occupational Personality Questionnaire OPQ32r measures workplace style. Consider it as a
  complementary measure for open hiring batteries, never when restricted to named skills.
- Assessment for re-skilling or a talent audit should measure current skills and provide
  developmental feedback. Distinguish Global Skills Assessment from its Development Report.
  Include job-specific feedback where available. Match the audience (individual vs manager).
- Leadership benchmarking needs the underlying instrument and relevant leadership and
  competency reports. Prefer newer report editions when equivalent. A report alone is not a test.
- For voice roles distinguish spoken fluency (exact SVAR locale), task simulations (call
  handling vs phone service), and service behaviours. Prefer the relevant channel and level.
- A language of administration is not a skill. Never offer a language exam just for translation.
  For sensitive records consider reliability; for documentation consider terminology and word processing.
- For safety-sensitive work distinguish reliability, industry-specific behaviour and safety knowledge.
- For unsupported programming languages, prefer language-neutral live coding and directly related
  skills over another language. Never promise compiler support or invent language coverage.
- For quantitative work consider basic statistics alongside subject knowledge. Match finance tasks
  to financial accounting rather than generic banking where appropriate.
- Quick screening favors brief quizzes before longer simulations. Explicit hands-on requests
  favor simulations. If the user says 'only', omit all extra measures.
- Prefer a direct measurement to its score report. For a report-based solution include the
  instrument it draws on. For competency comparisons use Universal Competency Report 2.0.
  Default to individual contributors unless managing people is explicit. Prefer 2.0 over 1.0.
- Avoid stacking a general reasoning test on a specific reasoning test. Don't pair a test
  with its own ability report unless asked. For safety and reliability, DSI is the brief screener.
- Where the requirement is a quick screen, place one quiz per skill first, then an optional
  work-style assessment before any hands-on follow-ups. Do not repeat editions.
"""
