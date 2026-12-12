"""Conversation policy: interpret -> retrieve per requirement -> model relevance -> coverage selection
-> deterministic validation. Stateless: everything is rebuilt from the request's history."""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from . import config, llm, memory
from .bm25 import BM25Index, tokenize
from .catalog import TYPE_CODES, Catalog, Product
from .constraints import Constraints, parse_text, violation
from .guidance import balance, expand, question, SELECTION_GUIDE
from .fallback import (apply_edits, compare_reply, is_compare, is_confirmation, is_injection, is_out_of_scope,
                       is_strict, requested_count, split_requirements)
from .prompts import COMPARE_SYSTEM, INTERPRET_SYSTEM, RANK_SYSTEM, SELECT_SYSTEM
from .retrieval import HybridRetriever
from .schemas import ChatResponse, Message, Recommendation
from .selection import PRIORITY_WEIGHT, Requirement, select

log = logging.getLogger("shl.agent")
ACTIONS = {"clarify", "recommend", "compare", "confirm", "refuse"}
KINDS = {"skill", "ability", "personality", "situational", "simulation", "language", "safety", "report", "other"}
MAX_CLARIFY_TURNS = 1
CARDS_PER_REQUIREMENT = 8
_URL = re.compile(r"https?://[^\s<>\"')\]]+")
REFUSAL = ("I can only help with choosing and comparing SHL assessments from the catalog, so I can't advise on "
           "that. Happy to continue with your assessment shortlist.")


def _ints(v: Any) -> list[int]:
    out = []
    for x in v if isinstance(v, list) else []:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            continue
    return out


def _num(v: Any) -> int | None:
    try:
        n = int(v)
        return n if 0 < n <= 600 else None
    except (TypeError, ValueError):
        return None


@dataclass
class Brief:
    action: str = "recommend"
    question: str = ""
    requirements: list[Requirement] = field(default_factory=list)
    include_ids: list[int] = field(default_factory=list)
    exclude_ids: list[int] = field(default_factory=list)
    keep_current: bool = False
    constraints: Constraints = field(default_factory=Constraints)
    count: int | None = None
    only_named: bool = False
    unsupported: list[str] = field(default_factory=list)
    finalised: bool = False

    @classmethod
    def from_json(cls, d: dict[str, Any], catalog: Catalog) -> "Brief":
        action = str(d.get("action", "recommend")).lower().strip()
        reqs = []
        for r in d.get("requirements") or []:
            if not isinstance(r, dict) or not str(r.get("query") or r.get("need") or "").strip():
                continue
            pr = str(r.get("priority", "important")).lower()
            kind = str(r.get("kind", "skill")).lower()
            reqs.append(Requirement(
                need=str(r.get("need") or r.get("query"))[:80], query=str(r.get("query") or r.get("need"))[:160],
                priority=pr if pr in PRIORITY_WEIGHT else "important", kind=kind if kind in KINDS else "other",
            ))
        types = {str(t).strip().upper() for t in d.get("exclude_types") or [] if str(t).strip().upper() in TYPE_CODES.values()}
        valid = lambda ids: [i for i in ids if i in catalog.by_id]  # noqa: E731
        exclude = valid(_ints(d.get("exclude_ids")))
        return cls(
            action=action if action in ACTIONS else "recommend",
            question=str(d.get("question") or "").strip(),
            requirements=reqs[:8],
            include_ids=[i for i in valid(_ints(d.get("include_ids"))) if i not in exclude],
            exclude_ids=exclude,
            keep_current=bool(d.get("keep_current")),
            constraints=Constraints(
                max_each=_num(d.get("max_minutes_each")), max_total=_num(d.get("max_minutes_total")),
                language=str(d.get("language") or "").strip(), exclude_types=types, exclude_ids=set(exclude),
            ),
            count=_num(d.get("count")),
            only_named=bool(d.get("only_named")),
            unsupported=[str(x) for x in d.get("unsupported") or []][:5],
            finalised=bool(d.get("user_finalised")),
        )


def transcript(messages: list[Message], max_chars: int = 7000) -> str:
    text = "\n".join(f"[{i + 1}] {m.role.upper()}: {m.content}" for i, m in enumerate(messages))
    return text[-max_chars:]


class Agent:
    def __init__(self, catalog: Catalog, bm25: BM25Index, retriever: HybridRetriever) -> None:
        self.catalog, self.bm25, self.retriever = catalog, bm25, retriever
        self.directory = "\n".join(f"{p.pid}|{p.name}|{p.test_type}" for p in catalog.products)

    # ------------------------------------------------------------------ entry points
    async def respond(self, messages: list[Message]) -> ChatResponse:
        resp, _ = await self.respond_traced(messages)
        return resp

    async def respond_traced(self, messages: list[Message], use_llm: bool = True) -> tuple[ChatResponse, dict]:
        prev = memory.previous_shortlist(messages, self.catalog)
        trace: dict[str, Any] = {"fallback": False, "prev": [p.pid for p in prev]}
        last = messages[-1].content
        if is_injection(last) or re.search(r"\b(legally|legal advice|salary negotiation)\b", last, re.I):
            trace["action"] = "refuse"
            return ChatResponse(reply=REFUSAL, recommendations=[], end_of_conversation=False), trace
        users = [m.content for m in messages if m.role == "user"]
        if not prev and not is_out_of_scope(last):
            ask = question("\n".join(users), self.catalog, len(users))
            if ask and not any(m.role == "assistant" and m.content == ask for m in messages):
                trace["action"] = "clarify"
                return ChatResponse(reply=ask, recommendations=[], end_of_conversation=False), trace
        if use_llm:
            try:
                resp = await asyncio.wait_for(self._llm_path(messages, prev, trace), timeout=config.REQUEST_DEADLINE_S)
                return self._finalise(resp), trace
            except Exception as exc:
                log.warning("LLM path failed (%s); deterministic fallback", type(exc).__name__)
        trace["fallback"] = True
        return self._finalise(self._fallback(messages, prev, trace)), trace

    # ------------------------------------------------------------------ model path
    async def _llm_path(self, messages: list[Message], prev: list[Product], trace: dict) -> ChatResponse:
        current = "\n".join(f"{i}. [{p.pid}] {p.name}" for i, p in enumerate(prev, 1)) or "(none)"
        payload = (f"CATALOG DIRECTORY (id|name|type):\n{self.directory}\n\nCURRENT SHORTLIST:\n{current}\n\n"
                   f"CONVERSATION:\n{transcript(messages)}")
        brief = Brief.from_json(await llm.chat_json(INTERPRET_SYSTEM, payload, max_tokens=900, required=("action", "requirements")), self.catalog)
        user_turns = sum(m.role == "user" for m in messages)
        if brief.action == "clarify" and re.search(r"re-?skill|upskill|talent audit", messages[-1].content, re.I) and brief.requirements:
            brief.action = "recommend"
        if brief.action == "clarify" and (self._clarify_turns(messages) >= MAX_CLARIFY_TURNS or user_turns >= 5):
            brief.action = "recommend"
        if brief.action == "confirm" and not prev:
            brief.action = "recommend"
        brief.constraints = brief.constraints.merge(parse_text(messages[-1].content))
        if re.search(r"\bhybrid\b", messages[-1].content, re.I) and any(
                m.role == "assistant" and "accept a hybrid" in m.content for m in messages):
            brief.constraints.language = ""
        trace.update(action=brief.action, requirements=[r.need for r in brief.requirements],
                     constraints=brief.constraints.__dict__ | {"exclude_types": sorted(brief.constraints.exclude_types),
                                                               "exclude_ids": sorted(brief.constraints.exclude_ids)})

        if brief.action == "refuse":
            return ChatResponse(reply=REFUSAL, recommendations=[], end_of_conversation=False)
        if brief.action == "clarify":
            q = brief.question or "Could you tell me the role and the main skills or behaviours you want to assess?"
            return ChatResponse(reply=q, recommendations=[], end_of_conversation=False)
        if brief.action == "confirm":
            items = [p for p in prev if violation(p, brief.constraints) is None]
            return self._list_response("Confirmed. This is your final shortlist.", items, prev, end=True)
        if brief.action == "compare":
            return await self._compare(messages, brief, prev)
        return await self._recommend(messages, brief, prev, trace)

    async def _recommend(self, messages: list[Message], brief: Brief, prev: list[Product], trace: dict) -> ChatResponse:
        reqs = brief.requirements
        if not reqs and not brief.include_ids and not (brief.keep_current and prev):
            text = " ".join(m.content for m in messages if m.role == "user")
            reqs = [Requirement(need=q, query=q, priority="critical") for q in split_requirements(text)]
        user_text = " ".join(m.content for m in messages if m.role == "user")
        extra = expand(user_text) if reqs and not brief.only_named and not prev else []
        result = await self.retriever.retrieve([r.query for r in reqs] + extra, pool_size=80)
        for r in reqs:
            r.candidates = result.per_query.get(r.query.strip(), [])
        trace["dense_used"] = result.dense_used
        trace["candidates"] = {r.need: r.candidates for r in reqs}
        trace["queries"] = {r.need: r.query for r in reqs}
        trace["priorities"] = {r.need: r.priority for r in reqs}

        reply, llm_pick = "", []
        if reqs and not brief.only_named:
            reply, llm_pick = await self._llm_select(messages, brief, prev, result.pool, trace)
            if llm_pick is None:
                llm_pick = []
                reply = await self._rank(messages, reqs, brief.constraints)
            elif not llm_pick and not brief.include_ids and not brief.keep_current:
                return ChatResponse(reply=reply or "I couldn't verify an exact fit. Would you consider alternatives?")
        trace["model_rank"] = {r.need: r.model_rank for r in reqs}
        trace["llm_pick"] = [p.pid for p in llm_pick]

        protected = [self.catalog.by_id[i] for i in brief.include_ids]
        if brief.keep_current:
            protected += [p for p in prev if p.pid not in brief.constraints.exclude_ids]
        protected = list(dict.fromkeys(protected))
        conflicts = [(p, violation(p, brief.constraints)) for p in protected if violation(p, brief.constraints)]
        if brief.only_named:
            sel = select(self.catalog, [], brief.constraints, protected, count=brief.count or 10)
        elif llm_pick:  # same eligibility checks as every other path
            sel = select(self.catalog, [], brief.constraints, protected + llm_pick, count=brief.count or 10)
        else:
            sel = select(self.catalog, reqs, brief.constraints, protected, count=brief.count)
        items = sel.items
        trace["final"] = [p.pid for p in items]
        trace["rejected"] = {str(k): v for k, v in list(sel.rejected.items())[:20]}

        if conflicts and (brief.only_named or not items):
            p, why = conflicts[0]
            return ChatResponse(
                reply=f"{p.name} is {why} according to the catalog. Would you like me to relax that constraint, "
                      f"or suggest an alternative?", recommendations=[], end_of_conversation=False)
        if not items:
            missing = ", ".join(brief.unsupported) or "those requirements"
            return ChatResponse(
                reply=f"I couldn't find a catalog assessment that satisfies {missing} under the current constraints. "
                      "Would you like me to suggest the closest alternatives or relax a constraint?",
                recommendations=[], end_of_conversation=False)
        if brief.unsupported and not reply:
            reply = f"The catalog has no dedicated test for {', '.join(brief.unsupported)}; these are the closest fits."
        end = brief.finalised
        return self._list_response(reply or "Here is the recommended shortlist.", items, prev, end=end)

    async def _llm_select(self, messages: list[Message], brief: Brief, prev: list[Product],
                          pool: list[int], trace: dict) -> tuple[str, list[Product] | None]:
        """Rank a bounded, evidence-backed menu. Model IDs must be in this exact menu."""
        ids = list(dict.fromkeys([p.pid for p in prev] + brief.include_ids + pool))
        ids = [i for i in ids if violation(self.catalog.by_id[i], brief.constraints) is None][:90]
        text = " ".join(m.content for m in messages if m.role == "user")
        if re.search(r"assessed in|administered in|available in|delivered in", text, re.I) and not re.search(
                r"proficiency|language test|spoken|fluency", text, re.I):
            ids = [i for i in ids if not re.match(r"SVAR|Written |Reading Comprehension - ", self.catalog.by_id[i].name)]
        trace["menu"] = ids
        cards = "\n".join(self.catalog.by_id[i].card(120) for i in ids)
        current = "\n".join(f"[{p.pid}] {p.name}" for p in prev) or "(none)"
        needs = "; ".join(f"{r.query} ({r.priority})" for r in brief.requirements)
        payload = (f"ELIGIBLE CANDIDATES:\n{cards}\n\nCURRENT SHORTLIST:\n{current}\n\n"
                   f"SUGGESTED SEARCHES (may be wrong): {needs}\n\n"
                   f"CONVERSATION (authoritative for requirements):\n{transcript(messages)}")
        try:
            out = await llm.chat_json(SELECT_SYSTEM + SELECTION_GUIDE, payload, max_tokens=700, required=("recommendation_ids",))
        except llm.LLMError:
            return "", None
        picked = [self.catalog.by_id[i] for i in _ints(out.get("recommendation_ids")) if i in ids]
        picked = list(dict.fromkeys(picked))[:10]
        if (not prev and not brief.count and not brief.only_named and not brief.include_ids
                and brief.constraints.max_total is None):
            picked = balance(text, picked, [self.catalog.by_id[i] for i in ids])
        return str(out.get("reply") or ""), picked

    async def _rank(self, messages: list[Message], reqs: list[Requirement], cons: Constraints) -> str:
        """Ask the model which focused candidates satisfy each requirement. Failure keeps retrieval-only scores."""
        shown: list[int] = []
        allowed: list[list[int]] = []
        lines = []
        for i, r in enumerate(reqs):
            ids = [pid for pid in r.candidates if violation(self.catalog.by_id[pid], cons) is None][:CARDS_PER_REQUIREMENT]
            shown += [pid for pid in ids if pid not in shown][:48 - len(shown)]
            ids = [pid for pid in ids if pid in shown]
            allowed.append(ids)
            lines.append(f"{i}. {r.need} ({r.priority}, {r.kind}) -> candidates {ids}")
        cards = "\n".join(self.catalog.by_id[pid].card(220) for pid in shown[:48])
        user_text = "\n".join(f"- {m.content}" for m in messages if m.role == "user")[-2500:]
        payload = f"RECRUITER SAID:\n{user_text}\n\nREQUIREMENTS:\n" + "\n".join(lines) + f"\n\nCANDIDATES:\n{cards}"
        try:
            out = await llm.chat_json(RANK_SYSTEM, payload, max_tokens=700, required=("rankings",))
        except llm.LLMError:
            return ""
        rankings = out.get("rankings") if isinstance(out.get("rankings"), dict) else {}
        for i, r in enumerate(reqs):
            if isinstance(rankings.get(str(i)), list):
                r.model_rank = [pid for pid in _ints(rankings[str(i)]) if pid in allowed[i]][:4]
        return str(out.get("reply") or "")

    async def _compare(self, messages: list[Message], brief: Brief, prev: list[Product]) -> ChatResponse:
        ids = list(dict.fromkeys(brief.include_ids + [p.pid for p in self.catalog.find_names_in(messages[-1].content)]))
        if not ids:
            ids = [p.pid for p in prev]
        records = "\n".join(self.catalog.by_id[i].card(700) for i in ids[:6])
        out = await llm.chat_json(COMPARE_SYSTEM, f"QUESTION: {messages[-1].content}\n\nRECORDS:\n{records}", max_tokens=500,
                                  required=("reply",))
        reply = str(out.get("reply") or "").strip() or "The catalog records for these products are listed below."
        if prev:
            return self._list_response(reply, prev, prev, end=False, note_changes=False)
        return ChatResponse(reply=reply, recommendations=[], end_of_conversation=False)

    # ------------------------------------------------------------------ deterministic fallback
    def _fallback(self, messages: list[Message], prev: list[Product], trace: dict) -> ChatResponse:
        last = messages[-1].content
        user_text = " ".join(m.content for m in messages if m.role == "user")
        cons = parse_text(last)
        if is_out_of_scope(last):
            trace["action"] = "refuse"
            return ChatResponse(reply=REFUSAL, recommendations=[], end_of_conversation=False)
        if prev and is_confirmation(last):
            trace["action"] = "confirm"
            return self._list_response("Confirmed. This is your final shortlist.", prev, prev, end=True)
        if prev:
            items, changed = apply_edits(last, prev, self.catalog, self.bm25)
            if changed:
                trace["action"] = "edit"
                items = [p for p in items if violation(p, cons) is None]
                if items:
                    return self._list_response("Updated the shortlist.", items, prev, end=False)
        named = self.catalog.find_names_in(last)
        if is_compare(last):
            trace["action"] = "compare"
            targets = named or [p for p in (self.catalog.resolve(t) for t in re.split(r"\band\b|,|\bvs\.?\b", last)) if p]
            reply = compare_reply(targets)
            if prev:
                return self._list_response(reply, prev, prev, end=False, note_changes=False)
            return ChatResponse(reply=reply, recommendations=[], end_of_conversation=False)
        strict = is_strict(last)
        conflicts = [(p, violation(p, cons)) for p in named if violation(p, cons)]
        if conflicts:
            p, why = conflicts[0]
            trace["action"] = "clarify"
            return ChatResponse(reply=f"{p.name} is {why} according to the catalog. Would you like to relax that "
                                      "constraint or consider an alternative?", recommendations=[], end_of_conversation=False)
        if named and strict:
            trace.update(action="recommend", final=[p.pid for p in named])
            return self._list_response("Here is the assessment you asked for.", named, prev, end=False)
        query_text = last if prev else user_text
        if len(tokenize(query_text)) < 3 and not named:
            trace["action"] = "clarify"
            return ChatResponse(reply="Could you tell me the role you're hiring for and the main skills or behaviours to assess?",
                                recommendations=[], end_of_conversation=False)
        top = self.bm25.search(query_text, top_k=3)
        if not named and (not top or top[0][1] < 4.0 or (strict and top[0][1] < 9.0)):
            trace["action"] = "clarify"
            return ChatResponse(reply="I couldn't find a catalog assessment that clearly matches that. Which role and "
                                      "skills should the assessments cover, and are close alternatives acceptable?",
                                recommendations=[], end_of_conversation=False)
        variants = [self.catalog.by_id[pid] for pid, _ in top]
        if len(variants) >= 2 and variants[0].family == variants[1].family and variants[0].name != variants[1].name:
            trace["action"] = "clarify"
            options = " or ".join(p.name for p in variants if p.family == variants[0].family)
            return ChatResponse(reply=f"Which version do you need: {options}?", recommendations=[], end_of_conversation=False)
        reqs = [Requirement(need=q, query=q, priority="critical",
                            candidates=[pid for pid, _ in self.bm25.search(q, top_k=24)])
                for q in split_requirements(query_text)]
        count = requested_count(last)
        sel = select(self.catalog, reqs, cons, protected=named, count=count, max_items=5, min_gain=0.25)
        trace.update(action="recommend", requirements=[r.need for r in reqs], final=[p.pid for p in sel.items])
        if not sel.items:
            return ChatResponse(reply="I couldn't find an assessment that fits those constraints. Could you relax one of them?",
                                recommendations=[], end_of_conversation=False)
        return self._list_response("Here are the closest catalog matches for what you described.", sel.items, prev, end=False)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _clarify_turns(messages: list[Message]) -> int:
        return sum(1 for m in messages if m.role == "assistant" and "?" in m.content and " | https://" not in m.content)

    def _list_response(self, reply: str, items: list[Product], prev: list[Product], end: bool,
                       note_changes: bool = True) -> ChatResponse:
        items = items[:10]
        if note_changes and prev:
            added = [p.name for p in items if p not in prev]
            removed = [p.name for p in prev if p not in items]
            delta = []
            if added:
                delta.append("Added: " + ", ".join(added) + ".")
            if removed:
                delta.append("Removed: " + ", ".join(removed) + ".")
            if delta:
                reply = f"{reply} {' '.join(delta)}"
        text = f"{reply.strip()}\n\n{memory.render(items)}" if items else reply
        recs = [Recommendation(name=p.name, url=p.url, test_type=p.test_type) for p in items]
        return ChatResponse(reply=text, recommendations=recs, end_of_conversation=end and bool(items))

    def _finalise(self, resp: ChatResponse) -> ChatResponse:
        """Last guard: catalog identity of every item and no unverified URL anywhere in the reply prose."""
        recs = [r for r in resp.recommendations
                if r.url in self.catalog.by_url and self.catalog.by_url[r.url].name == r.name][:10]
        reply = _URL.sub(lambda m: m.group(0) if m.group(0).rstrip(".,;") in self.catalog.by_url else "", resp.reply)
        return ChatResponse(reply=reply.strip() or "How can I help with SHL assessments?", recommendations=recs,
                            end_of_conversation=resp.end_of_conversation and bool(recs))
