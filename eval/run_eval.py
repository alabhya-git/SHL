"""Replay public sample conversations against the agent and report Recall@5.

User turns are replayed in order; the agent's own replies form the history. We stop at the first
turn where the agent commits to a shortlist (as the evaluator's simulated user does) and score it
against the sample's final labelled shortlist. Usage: python -m eval.run_eval [--k 5]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from pathlib import Path

from app.main import agent, catalog
from app.schemas import Message

CASES = Path(__file__).resolve().parent.parent / "sample_cases"
_URL = re.compile(r"<(https://www\.shl\.com/[^>]+)>")


def parse_case(path: Path) -> tuple[list[str], list[str], list[str]]:
    text = path.read_text(encoding="utf-8")
    users = [re.sub(r"^> ?", "", b, flags=re.M).strip()
             for b in re.findall(r"\*\*User\*\*\s*\n((?:>.*\n?)+)", text)]
    tables = [t for t in re.split(r"### Turn \d+", text) if _URL.search(t)]
    first = list(dict.fromkeys(_URL.findall(tables[0]))) if tables else []
    last = list(dict.fromkeys(_URL.findall(tables[-1]))) if tables else []
    return users, first, last


async def run_case(path: Path, k: int) -> dict:
    users, first_lbl, last_lbl = parse_case(path)
    history: list[Message] = []
    recs: list[str] = []
    turns, lat = 0, []
    for u in users:
        history.append(Message(role="user", content=u))
        t0 = time.perf_counter()
        resp = await agent.respond(history)
        lat.append(time.perf_counter() - t0)
        turns += 1
        assert all(r.url in catalog.by_url for r in resp.recommendations)
        history.append(Message(role="assistant", content=resp.reply))
        if resp.recommendations:
            recs = [r.url for r in resp.recommendations]
            break
    top = set(recs[:k])
    r_last = len(top & set(last_lbl)) / len(last_lbl) if last_lbl else 0.0
    r_first = len(top & set(first_lbl)) / len(first_lbl) if first_lbl else 0.0
    return {"case": path.stem, "turns": turns, "recall_last": r_last, "recall_first": r_first,
            "n_recs": len(recs), "max_latency": max(lat), "latencies": lat,
            "missed": [catalog.by_url[u].name for u in last_lbl if u not in top]}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default="eval/results.json")
    args = ap.parse_args()
    cases = sorted(CASES.glob("C*.md"), key=lambda p: int(p.stem[1:]))
    sem = asyncio.Semaphore(3)

    async def bounded(p: Path) -> dict:
        async with sem:
            return await run_case(p, args.k)

    results = await asyncio.gather(*(bounded(p) for p in cases))
    for r in results:
        print(f"{r['case']:>4} turns={r['turns']} R@5(final)={r['recall_last']:.2f} R@5(first)={r['recall_first']:.2f} "
              f"n={r['n_recs']} lat={r['max_latency']:.1f}s missed={r['missed']}")
    lats = sorted(x for r in results for x in r["latencies"])
    summary = {
        "mean_recall_final": statistics.mean(r["recall_last"] for r in results),
        "mean_recall_first": statistics.mean(r["recall_first"] for r in results),
        "mean_turns": statistics.mean(r["turns"] for r in results),
        "p95_latency": lats[int(0.95 * (len(lats) - 1))],
    }
    print(json.dumps(summary, indent=2))
    Path(args.out).write_text(json.dumps({"summary": summary, "cases": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
