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


def repair_truncated(text: str) -> dict[str, Any] | None:
    """Recover the longest valid prefix of a truncated JSON object by closing open strings/brackets."""
    start = text.find("{")
    if start < 0:
        return None
    body = text[start:]
    cuts = [i for i, ch in enumerate(body) if ch in ",]}\""][::-1][:300]
    for cut in cuts:
        candidate = body[: cut + 1] if body[cut] in "]}\"" else body[:cut]
        stack, in_str, esc = [], False, False
        for ch in candidate:
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]" and stack:
                stack.pop()
        fixed = candidate + ('"' if in_str else "") + "".join(reversed(stack))
        try:
            obj = json.loads(fixed)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj:
            return obj
    return None


def parse_json_object(text: str, required: tuple[str, ...] = ()) -> dict[str, Any]:
    """Decode the OUTERMOST JSON object (starting at the first '{'); repair it if truncated.

    Never falls through to a nested object, and rejects replies missing required top-level keys.
    """
    start = text.find("{")
    if start < 0:
        raise LLMError("no JSON object in reply")
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except ValueError:
        obj = repair_truncated(text[start:])
    if not isinstance(obj, dict) or any(k not in obj for k in required):
        raise LLMError("JSON reply missing required keys")
    return obj


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {config.api_key()}"}


async def chat_json(system: str, user: str, max_tokens: int = 900, timeout: float = config.LLM_TIMEOUT_S,
                    required: tuple[str, ...] = ()) -> dict[str, Any]:
    """Call the chat model and parse a single JSON object from its reply."""
    if not config.base_url():
        raise LLMError("no base url")
    body = {
        "model": config.CHAT_MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": 0,
        # Verified on the gateway: without this, hidden reasoning consumed up to 700 of 900 output
        # tokens and truncated (or emptied) the JSON reply.
        "reasoning_effort": "none",
    }
    last: Exception | None = None
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                r = await client.post(f"{config.base_url()}/chat/completions", headers=_headers(), json=body)
            r.raise_for_status()
            choice = r.json()["choices"][0]
            text = choice["message"]["content"] or ""
            try:
                return parse_json_object(text, required)
            except LLMError:
                log.warning("unparseable reply: finish=%s len=%d head=%.80r", choice.get("finish_reason"), len(text), text)
                raise
        except (httpx.HTTPError, KeyError, ValueError, LLMError) as exc:
            last = exc
            log.warning("chat attempt %d failed: %s", attempt + 1, type(exc).__name__)
            if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError)):
                break  # gateway unreachable or slow: retrying would only burn the request deadline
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
