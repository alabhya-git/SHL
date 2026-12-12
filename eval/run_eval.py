"""Evaluate the agent on the public sample conversations with per-stage diagnostics.

Modes
  replay : the sample's user turns are sent in order (the agent's own replies form the history).
  sim    : closed loop. An LLM plays the recruiter, opening with the sample's first message and answering
           only from the facts in the sample's user turns (up to the first shortlist), saying "no preference"
           otherwise, like the official harness. The conversation stops at the first shortlist or 8 turns.

The first committed shortlist is scored with Recall@5 against the sample's first and final labelled
tables. For each relevant product the failure stage is recorded:
  retrieval  - missing from the eligible selector menu when one was constructed
  ranking    - retrieved but not selected into the top five
Usage: python -m eval.run_eval [--mode replay|sim] [--out eval/results_replay.json]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from pathlib import Path

from app import llm
from app.main import agent, catalog
from app.retrieval import round_robin
from app.schemas import Message

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "sample_cases"
_URL = re.compile(r"<(https://www\.shl\.com/[^>]+)>")

SIM_SYSTEM = """You play a recruiter talking to an SHL assessment assistant. Your FACTS are below.
Answer the assistant's latest message briefly (1-2 sentences) and truthfully using only your facts.
If asked something your facts don't cover, say you have no preference. Do not invent new needs.
Do not reveal all facts at once unless asked. Output ONLY JSON: {"message": "..."}"""


def parse_case(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    turns = re.split(r"(?m)^### Turn \d+", text)[1:]
    users, first, last, first_turn = [], [], [], None
    for i, part in enumerate(turns, 1):
        question, answer = part.split("**Agent**", 1)
        users.append("\n".join(re.findall(r"(?m)^> ?(.*)$", question)).strip())
        urls = list(dict.fromkeys(_URL.findall(answer)))
        if urls:
            if first_turn is None:
                first, first_turn = urls, i
            last = urls
    return {"users": users, "first": first, "last": last, "first_turn": first_turn}


async def simulated_reply(facts: list[str], history: list[Message]) -> str:
    convo = "\n".join(f"{m.role.upper()}: {m.content}" for m in history[-6:])
    out = await llm.chat_json(SIM_SYSTEM, "FACTS:\n- " + "\n- ".join(facts) + f"\n\nCONVERSATION:\n{convo}",
                              max_tokens=200)
    return str(out.get("message") or "No preference.")


def recall(items: list[str], labels: list[str], k: int = 5) -> float:
    return len(set(items[:k]) & set(labels)) / len(labels) if labels else 0.0


async def run_case(path: Path, mode: str) -> dict:
    case = parse_case(path)
    facts = case["users"][: case["first_turn"] or len(case["users"])]
    history: list[Message] = []
    turns, latencies, commit, trace_at_commit, actions = 0, [], [], {}, []
    fallback_any = False
    next_user = case["users"][0]
    while turns < 8:
        history.append(Message(role="user", content=next_user))
        t0 = time.perf_counter()
        resp, trace = await agent.respond_traced(history)
        latencies.append(time.perf_counter() - t0)
        turns += 1
        fallback_any |= trace.get("fallback", False)
        actions.append(trace.get("action"))
        assert all(r.url in catalog.by_url for r in resp.recommendations)
        history.append(Message(role="assistant", content=resp.reply))
        if resp.recommendations:
            commit, trace_at_commit = [r.url for r in resp.recommendations], trace
            break
        if mode == "replay":
            if turns >= len(case["users"]):
                break
            next_user = case["users"][turns]
        else:
            next_user = await simulated_reply(facts, history)

    cands = trace_at_commit.get("candidates", {})
    lists = list(cands.values())
    menu = trace_at_commit.get("menu")
    url_of = lambda ids: [catalog.by_id[i].url for i in ids]  # noqa: E731
    stages = {}
    for u in case["last"]:
        pid = catalog.by_url[u].pid
        if u in commit[:5]:
            stages[catalog.by_url[u].name] = f"hit@{commit.index(u) + 1}"
        elif menu is not None and pid not in menu:
            stages[catalog.by_url[u].name] = "retrieval"
        else:
            stages[catalog.by_url[u].name] = "ranking" + (f" (pos {commit.index(u) + 1})" if u in commit else "")
    return {
        "case": path.stem, "mode": mode, "turns": turns, "reference_commit_turn": case["first_turn"],
        "actions": actions, "fallback": fallback_any,
        "requirements": trace_at_commit.get("requirements", []),
        "candidates": {k: [catalog.by_id[i].name for i in v[:8]] for k, v in cands.items()},
        "final": [catalog.by_url[u].name for u in commit],
        "recall_first": recall(commit, case["first"]), "recall_final": recall(commit, case["last"]),
        "menu_recall_final": recall(url_of(menu), case["last"], len(menu)) if menu is not None else None,
        "cand_recall24_final": recall(url_of(round_robin(lists, 24)), case["last"], 24),
        "cand_recall30_final": recall(url_of(round_robin(lists, 30)), case["last"], 30),
        "stages": stages, "latencies": latencies,
        "queries": trace_at_commit.get("queries", {}),
        "priorities": trace_at_commit.get("priorities", {}),
        "labels_first": case["first"], "labels_final": case["last"],
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["replay", "sim"], default="replay")
    ap.add_argument("--out", default=None)
    ap.add_argument("--concurrency", type=int, default=3)
    args = ap.parse_args()
    cases = sorted(CASES.glob("C*.md"), key=lambda p: int(p.stem[1:]))
    sem = asyncio.Semaphore(args.concurrency)

    async def bounded(p: Path) -> dict:
        async with sem:
            return await run_case(p, args.mode)

    results = await asyncio.gather(*(bounded(p) for p in cases))
    for r in results:
        print(f"{r['case']:>4} turns={r['turns']} (ref {r['reference_commit_turn']}) R@5 first={r['recall_first']:.2f} "
              f"final={r['recall_final']:.2f} cand@24={r['cand_recall24_final']:.2f} fb={r['fallback']} "
              f"actions={r['actions']}")
        misses = {k: v for k, v in r["stages"].items() if not v.startswith("hit")}
        if misses:
            print("       missed:", misses)
    lats = sorted(x for r in results for x in r["latencies"])
    stages = [v.split(" ")[0] for r in results for v in r["stages"].values() if not v.startswith("hit")]
    menus = [r["menu_recall_final"] for r in results if r["menu_recall_final"] is not None]
    summary = {
        "mode": args.mode,
        "menu_cases": len(menus),
        "mean_menu_recall_final": round(statistics.mean(menus), 4) if menus else None,
        "mean_recall_first": round(statistics.mean(r["recall_first"] for r in results), 4),
        "mean_recall_final": round(statistics.mean(r["recall_final"] for r in results), 4),
        "mean_cand_recall24_final": round(statistics.mean(r["cand_recall24_final"] for r in results), 4),
        "mean_cand_recall30_final": round(statistics.mean(r["cand_recall30_final"] for r in results), 4),
        "miss_stage_counts": {s: stages.count(s) for s in set(stages)},
        "clarified_cases": sum(r["turns"] > 1 for r in results),
        "fallback_cases": sum(r["fallback"] for r in results),
        "mean_turns": statistics.mean(r["turns"] for r in results),
        "p50_latency": round(lats[len(lats) // 2], 2), "p95_latency": round(lats[int(0.95 * (len(lats) - 1))], 2),
    }
    print(json.dumps(summary, indent=2))
    out = Path(args.out or f"eval/results_{args.mode}.json")
    out.write_text(json.dumps({"summary": summary, "cases": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
