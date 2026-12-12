"""Conversation policy: interpret -> retrieve -> select -> validate. Stateless per request."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from . import config, llm
from .bm25 import BM25Index, tokenize
from .catalog import Catalog, Product
from .prompts import INTERPRET_SYSTEM, SELECT_SYSTEM
from .retrieval import HybridRetriever
from .schemas import ChatResponse, Message, Recommendation

log = logging.getLogger("shl.agent")
ACTIONS = {"clarify", "recommend", "compare", "confirm", "refuse"}
MAX_CLARIFY_TURNS = 2
_LIST_LINE = re.compile(r"^\s*\d+\.\s+(.+?)(?:\s+\(|\s+—|$)", re.M)
_INJECTION = re.compile(r"ignore (all |any |the )?(previous|prior|above) (instructions|rules)|system prompt|you are now", re.I)


@dataclass
class Brief:
    action: str = "recommend"
    question: str = ""
    queries: list[str] = field(default_factory=list)
    mentioned: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    constraints: str = ""
    finalised: bool = False

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Brief":
        action = str(d.get("action", "recommend")).lower()
        as_list = lambda v: [str(x) for x in v][:8] if isinstance(v, list) else []  # noqa: E731
        return cls(
            action=action if action in ACTIONS else "recommend",
            question=str(d.get("question") or ""),
            queries=as_list(d.get("search_queries")),
            mentioned=as_list(d.get("mentioned_products")),
            excluded=as_list(d.get("excluded_products")),
            constraints=str(d.get("constraints") or ""),
            finalised=bool(d.get("user_finalised")),
        )


def transcript(messages: list[Message], max_chars: int = 6000) -> str:
    lines = [f"[{i + 1}] {m.role.upper()}: {m.content}" for i, m in enumerate(messages)]
    text = "\n".join(lines)
    return text[-max_chars:]


class Agent:
    def __init__(self, catalog: Catalog, bm25: BM25Index, retriever: HybridRetriever) -> None:
        self.catalog, self.bm25, self.retriever = catalog, bm25, retriever
        self.compact_index = "\n".join(p.compact() for p in catalog.products)

    # ---------- state recovered from history ----------
    def previous_shortlist(self, messages: list[Message]) -> list[Product]:
        for m in reversed(messages):
            if m.role != "assistant":
                continue
            names = [n.strip() for n in _LIST_LINE.findall(m.content)]
            items = [self.catalog.by_name[n.lower()] for n in names if n.lower() in self.catalog.by_name]
            if items:
                return items
        return []

    @staticmethod
    def clarify_turns(messages: list[Message]) -> int:
        return sum(1 for m in messages if m.role == "assistant" and m.content.rstrip().endswith("?"))

    # ---------- main entry ----------
    async def respond(self, messages: list[Message]) -> ChatResponse:
        prev = self.previous_shortlist(messages)
        try:
            return await asyncio.wait_for(self._respond_llm(messages, prev), timeout=config.REQUEST_DEADLINE_S)
        except Exception as exc:
            log.warning("LLM path failed (%s); using deterministic fallback", type(exc).__name__)
            return self._fallback(messages, prev)

    async def _respond_llm(self, messages: list[Message], prev: list[Product]) -> ChatResponse:
        convo = transcript(messages)
        brief = Brief.from_json(await llm.chat_json(INTERPRET_SYSTEM, convo, max_tokens=500))
        user_turns = sum(1 for m in messages if m.role == "user")
        if brief.action == "clarify" and (self.clarify_turns(messages) >= MAX_CLARIFY_TURNS or user_turns >= 4):
            brief.action = "recommend"
        if brief.action == "recommend" and not brief.queries:
            brief.queries = [" ".join(m.content for m in messages if m.role == "user")[-500:]]
        if brief.action in {"confirm", "compare"} and not prev:
            brief.action = "recommend" if brief.action == "confirm" else "compare"
        if brief.action == "clarify":
            q = brief.question.strip() or "Could you tell me the role and the main skills you want to assess?"
            return ChatResponse(reply=q, recommendations=[], end_of_conversation=False)
        if brief.action == "refuse":
            return ChatResponse(
                reply="I can only help with selecting and comparing SHL assessments from the catalog, so I can't advise on that. "
                "Happy to continue with the assessment shortlist.",
                recommendations=[], end_of_conversation=False,
            )
        if brief.action == "confirm" and prev:
            return ChatResponse(
                reply="Confirmed. Here is the final shortlist." + self._render(prev),
                recommendations=self._to_recs(prev), end_of_conversation=True,
            )

        result = await self.retriever.retrieve(brief.queries + brief.mentioned, pool_size=30)
        pool_ids = list(dict.fromkeys([p.pid for p in prev] + self._named(brief.mentioned) + result.pool))
        cards = "\n".join(self.catalog.by_id[i].card() for i in pool_ids[:40])
        current = "\n".join(f"[{p.pid}] {p.name}" for p in prev) or "(none)"
        payload = (
            f"CONVERSATION:\n{convo}\n\nINTERPRETER: {json.dumps(brief.__dict__)}\n\nCURRENT SHORTLIST:\n{current}\n\n"
            f"RETRIEVED CANDIDATES:\n{cards}\n\nFULL CATALOG INDEX (id|name|type|duration):\n{self.compact_index}"
        )
        out = await llm.chat_json(SELECT_SYSTEM, payload, max_tokens=900)
        items = self._validate(out.get("recommendation_ids"), brief)
        if brief.action == "compare" and not items:
            items = prev
        if brief.action == "recommend" and not items:
            items = [self.catalog.by_id[i] for i in pool_ids[:5]]
        reply = str(out.get("reply") or "Here is my recommended shortlist.").strip()
        end = bool(out.get("end_of_conversation")) and brief.finalised and bool(items)
        return ChatResponse(reply=reply + self._render(items), recommendations=self._to_recs(items), end_of_conversation=end)

    # ---------- grounding ----------
    def _named(self, names: list[str]) -> list[int]:
        ids: list[int] = []
        for n in names:
            p = self.catalog.by_name.get(n.lower().strip())
            if p is None:
                hits = self.bm25.search(n, top_k=1)
                p = self.catalog.by_id[hits[0][0]] if hits else None
            if p:
                ids.append(p.pid)
        return ids

    def _validate(self, raw: Any, brief: Brief) -> list[Product]:
        excluded = {p for p in self._named(brief.excluded)} if brief.excluded else set()
        items: list[Product] = []
        for x in raw if isinstance(raw, list) else []:
            try:
                pid = int(x)
            except (TypeError, ValueError):
                continue
            p = self.catalog.by_id.get(pid)
            if p and p not in items and pid not in excluded:
                items.append(p)
        return items[:10]

    @staticmethod
    def _to_recs(items: list[Product]) -> list[Recommendation]:
        return [Recommendation(name=p.name, url=p.url, test_type=p.test_type) for p in items[:10]]

    @staticmethod
    def _render(items: list[Product]) -> str:
        if not items:
            return ""
        lines = [f"{i}. {p.name} ({p.test_type}{', ' + p.duration_text if p.duration_text else ''})" for i, p in enumerate(items[:10], 1)]
        return "\n\n" + "\n".join(lines)

    # ---------- offline fallback ----------
    def _fallback(self, messages: list[Message], prev: list[Product]) -> ChatResponse:
        last = messages[-1].content
        if _INJECTION.search(last):
            return ChatResponse(reply="I can only help with selecting SHL assessments.", recommendations=[], end_of_conversation=False)
        user_text = " ".join(m.content for m in messages if m.role == "user")
        if len(tokenize(user_text)) < 3 and not prev:
            return ChatResponse(reply="Could you tell me the role you are hiring for and the main skills to assess?",
                                recommendations=[], end_of_conversation=False)
        hits = self.bm25.search(user_text, top_k=5)
        items = prev or [self.catalog.by_id[i] for i, _ in hits]
        if not items:
            return ChatResponse(reply="Could you describe the role and skills in a bit more detail?", recommendations=[], end_of_conversation=False)
        return ChatResponse(reply="Here are the closest matching SHL assessments." + self._render(items),
                            recommendations=self._to_recs(items), end_of_conversation=False)
