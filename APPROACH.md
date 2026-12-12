# Approach

## Problem framing
The evaluator replays persona conversations, stops at the first committed shortlist and scores Recall@5 against a
labelled list, with hard gates on schema, catalog-only URLs, an 8-turn cap and 30 s per call. So the design goal is:
commit early with a well-covered first shortlist, never emit anything outside the catalog, and never fail a request.

## Architecture (stateless, per request)
```
history -> interpreter (Haiku, JSON) -> policy guards -> per-requirement hybrid retrieval
        -> protected candidate pool -> selector (Haiku, JSON, ids only) -> deterministic validation -> response
```
1. **Interpreter** (`app/prompts.py`, `app/agent.py`): the numbered transcript (treated as data) is turned into a typed
   brief: action (`clarify | recommend | compare | confirm | refuse`), one short search phrase per requirement,
   mentioned/excluded products, constraints and whether the user finalised.
2. **Policy guards in code**: at most two clarification turns and none after user turn 4 (forced commit); confirm/compare
   without a prior list degrade safely; refusals return an empty list; the previous shortlist is reconstructed from the
   last assistant message's numbered list using exact catalog names (no server state).
3. **Retrieval** (`app/bm25.py`, `app/dense.py`, `app/retrieval.py`): for each requirement, field-weighted BM25
   (name x4, keys, levels, description; alias normalisation) and dense search over an embedded Chroma index of
   `text-embedding-3-small` vectors (1536-d, vectors passed explicitly, telemetry off). The two rankings are fused with
   RRF (k = 60). Per-requirement lists are merged round-robin by rank ("protected union") so a minor explicit skill
   (e.g. SQL inside a long JD) still reaches the pool instead of being drowned by the dominant skill.
4. **Selector**: Haiku receives the transcript, brief, current shortlist, ~30-40 retrieved candidate cards
   (type, duration, levels, languages, description) and a compact index of all 377 products (`id|name|type|duration`),
   and returns product **ids** plus a short reply. It is instructed to cover each explicit requirement with its most
   specific test, then add complementary components, and to edit rather than rebuild an existing list.
5. **Grounding**: ids are integer-checked against the catalog, deduplicated, filtered by excluded products and capped
   at 10; name, URL and `test_type` are always taken from the catalog record, never from the model. The shortlist is
   rendered by code into the reply so later turns can resolve references to it.

## Reliability
- `/health` doesn't depend on the network; the Chroma index is optional at runtime.
- LLM calls have timeouts, one retry, and a 24 s overall deadline. If anything fails, a deterministic BM25 fallback
  still returns a schema-valid answer (clarify if the input is too thin, otherwise top lexical matches).
- The gateway sometimes truncated JSON output. A tolerant parser takes the first decodable object, and a salvage
  step recovers the id list from truncated text (the ids are still validated).
- When embedding the whole catalog in one request the gateway returned 403. `build_index.py` splits a rejected batch in half until each part succeeds.

## Evaluation (measured, `python -m eval.run_eval`)
I replay the public conversations' user turns, stop at the first non-empty shortlist and score Recall@5 against the
sample's final labelled list (and against its first list). These are proxy labels: the replay doesn't adapt user answers the way the
evaluator's LLM simulator does.

| Iteration | Mean R@5 (first-list labels) | Mean R@5 (final labels) | P95 latency |
|---|---|---|---|
| v0: BM25 fallback only (LLM output unparseable) | 0.48 | 0.54 | 16.6 s |
| v1: JSON-first output + tolerant parsing | 0.53 | 0.48 | 18.4 s (10 parallel) / 6.4 s (3 parallel) |
| v2: truncation salvage + selection guidance | **0.56** | 0.49 | 9.7 s |

Unit and API tests (`pytest`) cover the schema, malformed input (422), long histories, offline fallback with an
unreachable gateway, catalog identity, BM25, RRF and JSON salvage. The official validator reports READY when run in `--url` mode.

## What didn't work / not done (time-boxed live session)
- Parallel calls to the gateway (10 at once) caused truncated replies and high latency, so the evaluation runs at most 3 conversations concurrently.
- Not yet run: the planned fusion grid (RRF k ∈ {10, 30, 60}, weighted fusion), Microsoft-Decision-1
  scoring, MMR vs coverage selection and a closed-loop LLM user simulator. The code keeps those as separate, swappable functions
  (`rrf(weights, k)`, retriever, selector) so they can be tested independently.
- Main known gap: the agent commits on turn 1 for most cases, while the reference conversations often ask one
  question first (spoken-language variant, day-one priorities). It also sometimes misses complementary
  general-ability and personality items.

## AI tools
Claude Code (Claude Opus) was used to write and debug the code, with the plan in `planning/` as the specification.
Every design choice above is implemented in code I can walk through.
