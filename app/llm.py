"""Minimal async client for the OpenAI-compatible gateway, with timeouts and bounded retries."""
from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

from . import config

log = logging.getLogger("shl.llm")


class LLMError(RuntimeError):
    pass


_IDS_RE = re.compile(r'"recommendation_ids"\s*:\s*\[([^\]]*)')
_REPLY_RE = re.compile(r'"reply"\s*:\s*"((?:[^"\\]|\\.)*)')


def salvage(text: str) -> dict[str, Any] | None:
    """Recover fields from a truncated selection reply; ids are revalidated against the catalog later."""
    m = _IDS_RE.search(text)
    if not m:
        return None
    ids = [int(x) for x in re.findall(r"\d+", m.group(1))]
    r = _REPLY_RE.search(text)
    reply = r.group(1).rsplit(".", 1)[0] + "." if r and "." in r.group(1) else ""
    return {"recommendation_ids": ids, "end_of_conversation": False, "reply": reply}


def parse_json_object(text: str) -> dict[str, Any]:
    """Return the first decodable JSON object in a model reply (tolerates surrounding prose)."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
            except ValueError:
                continue
            if isinstance(obj, dict):
                return obj
    raise LLMError("no JSON object in reply")


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {config.api_key()}"}


async def chat_json(system: str, user: str, max_tokens: int = 900, timeout: float = config.LLM_TIMEOUT_S) -> dict[str, Any]:
    """Call the chat model and parse a single JSON object from its reply."""
    if not config.base_url():
        raise LLMError("no base url")
    body = {
        "model": config.CHAT_MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    last: Exception | None = None
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                r = await client.post(f"{config.base_url()}/chat/completions", headers=_headers(), json=body)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"] or ""
            try:
                return parse_json_object(text)
            except LLMError:
                salvaged = salvage(text)
                if salvaged:
                    log.warning("truncated reply salvaged (len=%d)", len(text))
                    return salvaged
                raise
        except (httpx.HTTPError, KeyError, ValueError, LLMError) as exc:
            last = exc
            log.warning("chat attempt %d failed: %s", attempt + 1, type(exc).__name__)
            if isinstance(exc, httpx.TimeoutException):
                break
    raise LLMError(str(last))


async def embed(texts: list[str], timeout: float = config.EMBED_TIMEOUT_S) -> list[list[float]]:
    if not config.base_url() or not texts:
        raise LLMError("embedding unavailable")
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(
            f"{config.base_url()}/embeddings", headers=_headers(),
            json={"model": config.EMBED_MODEL, "input": texts, "dimensions": config.EMBED_DIM},
        )
    r.raise_for_status()
    data = sorted(r.json()["data"], key=lambda d: d["index"])
    return [d["embedding"] for d in data]
