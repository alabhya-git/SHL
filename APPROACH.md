# Approach

## Framing
The evaluator's simulated recruiter stops at the first committed shortlist and scores Recall@5. It also
hard-gates the schema, catalog-only URLs, 8 turns and 30 s per call. So the agent should commit early
with a well-covered list, never emit anything outside the catalog, and never fail a request.

## Pipeline (stateless; rebuilt from the history on every call)
```
history -> scope pre-check -> interpreter (Haiku, JSON) -> policy guards
        -> per-requirement hybrid retrieval (BM25 + Chroma dense, RRF) -> protected round-robin pool
        -> listwise selector (Haiku, ids only) -> shared eligibility check -> grounded response
```
- **Interpreter** (`prompts.py`): reads the transcript, the current shortlist and a names-only catalog directory.
  The directory gives it product identities so it can resolve "the OPQ" or "the second one" and spot
  unsupported skills. It returns an action (clarify/recommend/compare/confirm/refuse) plus typed
  requirements (need, query, priority, kind), explicit include/exclude ids, duration, language,
  excluded test types, count and `only_named`.
- **Clarification**: the prompt allows a question only when the answer changes the list. Examples are
  purpose for broad audiences, regional variants, priorities in long JDs, unsupported skills and
  constraint conflicts. Code caps clarification at one round and forces a commit by user turn 5.
- **Retrieval** (`bm25.py`, `dense.py`, `retrieval.py`): for each requirement, field-weighted BM25
  (name ×4) and `text-embedding-3-small` vectors in an embedded Chroma index. The two are fused with
  RRF (k=60). The pool is merged round-robin by rank so a minor skill is never crowded out.
- **Selection**: Haiku picks catalog ids from up to 40 eligible retrieved cards plus a compact catalog
  index. If that call fails, a deterministic xQuAD-style coverage selector (`selection.py`) takes over.
  It combines retrieval evidence with per-requirement model judgments, covers critical needs first and
  penalises near-duplicate variants.
- **Grounding** (`constraints.py`, `agent._finalise`): every path goes through one `violation()` check:
  exclusions, excluded types, per-test and total time (unknown durations fail strict limits) and
  language. This covers the model's picks, protected/kept items, confirmations and the fallback.
  Names, URLs and types always come from the catalog. Any URL in the reply prose that isn't in the
  catalog is stripped. An empty selection returns an honest message, never arbitrary pool items.
- **Memory** (`memory.py`): shortlists are rendered as `n. name | type | duration | url`, and the next
  turn recovers them by URL (with a longest-exact-name fallback). Tested on all 377 products, multi-item
  lists and prefix names such as "Graduate Scenarios" vs "Graduate Scenarios Profile Report".
- **Fallback** (`fallback.py`): deterministic rules handle scope/injection refusal, confirmations,
  ordinal/named add/drop/swap, catalog-only comparisons, strict "only X" requests, named-product
  conflicts, requested counts, variant questions, and clarifying when the lexical match is weak.

## Reliability findings
- Haiku spent hidden reasoning tokens (700 of 900) and returned truncated or empty JSON. Setting
  `reasoning_effort: "none"` (checked on the gateway) brought that to 0.
- The JSON parser decodes only the outermost object and repairs truncation. It rejects replies missing
  the required top-level keys instead of silently using a nested object.
- Chroma writes to its directory when opened, so the service opens a temporary copy of the committed index.
- Connection errors aren't retried. There's a 24 s request deadline, and `/health` never touches the network.

## Evaluation (measured; `python -m eval.run_eval`)
I replay the public user turns, score the first committed list (Recall@5) against the sample's first and
final tables, and attribute each miss to *retrieval* (not in any requirement's candidates) or *ranking*.

| Version | R@5 first labels | R@5 final labels | P95 |
|---|---|---|---|
| v1 baseline (LLM selector, no shared eligibility) | 0.562 | 0.485 | 9.7 s |
| v2 interpreter + coverage selector (reasoning tokens truncating JSON) | 0.347 | 0.372 | 14.7 s |
| v2 + `reasoning_effort:none` + strict parser | 0.418 | 0.484 | 11.6 s |
| v2 + listwise selector restored, shared eligibility | 0.535 | 0.495 | 7.2 s |
| **final: + one clarification round** | **0.575** | **0.535** | **6.0 s** |

Final misses: 11 retrieval and 11 ranking. Candidate Recall@24 against the final labels is 0.71, so
retrieval is now the main ceiling. The deterministic coverage selector scored lower than listwise
selection by Haiku, so it is kept only as the fallback.

Independent probe suite (`planning/probes.py`, 16 strict scenarios), offline fallback only:
**12/16** (the first version passed 1/16). Tests: 21 offline pytest cases (contract, malformed input,
memory round-trip, eligibility, fallback rules, JSON repair). The official validator reports READY.

## Limitations / not done
- Not run, for lack of time: the fusion grid (RRF k / weights / score fusion), Microsoft-Decision-1,
  the closed-loop simulator in `eval/run_eval.py --mode sim`, and the probe suite with the model online.
- The replay doesn't adapt to the agent's questions, which penalises clarifying, as in C5/C7.
- Recurring misses: complementary items (general ability, personality, report products) and
  spoken-language variants.

## AI tools
Claude Code (Claude Opus) wrote and debugged the code. Codex produced the research-based implementation
plan (`planning/`) and independently reviewed the code. Its review found the memory-reconstruction
bug, the validation bypass, the fallback probe failures and the nested-JSON parsing bug, all fixed above.
