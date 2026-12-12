# SHL assessment recommender

## Design

The first shortlist must stand on its own. A recruiter may later ask for a shorter test or a different skill, but a first-response evaluation cannot observe that correction. I therefore score the first commitment twice, once against the first published shortlist and once against the last.

The service reconstructs its state on every request. It reads the most recent numbered list by catalogue URL, with longest-name matching as a fallback. This makes an edit such as "replace the second one" possible even when only the assistant's text is replayed. The service keeps no session store.

The agent rejects injection attempts and out-of-scope requests. It asks about uncertainties that materially change the shortlist, such as the region of a spoken-language assessment, the purpose of a leadership programme, or conflicting language requirements. Deterministic questions can use the first two user turns. The interpreter gets a directory of catalogue titles and types, conversation history and the current list. It returns a structured action, separate needs, priorities, named products and constraints.

## Retrieval and ranking

1. Each need gets a short search phrase. For an open first request, a small vocabulary of job-related concepts adds searches that the interpreter may omit. Examples include statistics for quantitative work and dependability for safety-sensitive roles.
2. Field-weighted BM25 rewards precise skill names. Chroma supplies semantic neighbours from the committed text-embedding-3-small index. Equal-weight reciprocal rank fusion with k=60 combines their rankings per query. Round-robin merging gives each need a chance to contribute before another gets a second candidate. The retrieval pool holds up to 80 items.
3. The selector sees eligible cards with catalogue IDs, short descriptions, durations, levels and language samples. Its outputs must belong to that menu. For open initial requests, a transparent second pass combines reciprocal model rank with hand-tuned product preferences for distinct capabilities. For instance a quick screen favours short knowledge checks over long simulations. These preferences can promote an eligible item the model omitted. The adjustment is skipped for edits, fixed counts, explicit product inclusions and total time budgets.
4. Selection applies exclusions, language and timing constraints. The service constructs product names, types and URLs from catalogue records. If the selector returns an empty list, the agent can ask about alternatives. If the call fails, a requirement-level ranking and greedy coverage selector provide a recovery path. If interpretation fails, lexical retrieval and deterministic conversation rules remain available.

## Evaluation

Run `python -m eval.run_eval --mode replay` for fixed user turns or `--mode sim` for a model answering clarifications from the public user facts. Each run stops at the first nonempty shortlist. Scores are macro means of unique URL overlap in the first five divided by each reference set size. Later edits can change the target, and some lists contain more than five products.

| Public development run | First labels | Final labels | P95 per turn |
|---|---:|---:|---:|
| Initial listwise implementation | 0.562 | 0.485 | 9.7 s |
| Parser fix, listwise ranking and one clarification | 0.575 | 0.535 | 6.0 s |
| Targeted clarification and product guidance | 0.697 | 0.679 | 9.97 s |
| Expanded retrieval and bounded menu | 0.650 | 0.649 | 10.22 s |
| Added job-specific ranking preferences | 0.922 | 0.852 | 7.86 s |
| Final replay with level and channel matching | 0.967 | 0.897 | 5.80 s |
| Final simulated recruiter | 0.907 | 0.823 | 9.68 s |

The larger menu alone reduced first-list recall. In the final replay the eligible menu contained every final reference item, yet six items missed the first five. That separates ranking errors from retrieval gaps. The simulated run lost ground on the bilingual administration and multi-skill engineering requests. These are successive development runs on ten examples, with several changes between runs. They are neither isolated causal estimates nor held-out scores. The hand-tuned vocabulary and weights may overgeneralise to unfamiliar jobs. I would next test unseen paraphrases, exclusions, and role changes, then vary fusion weights with the ranking policy fixed.

## Reliability and AI assistance

Hidden reasoning consumed much of the gateway output budget in early experiments. Setting reasoning effort to none and validating the outer JSON object's required fields reduced empty or malformed responses. The model path has a 24-second deadline. Startup uses a temporary copy of the embedded index and needs no gateway call. The offline test suite covers the API, memory, fallback, constraints and ranking guards.

Claude Code built the initial service and debugged gateway handling. Codex helped plan, review and implement clarification, retrieval, selection, validation and evaluation changes. A shared pipeline write-up suggested short queries, complementary searches and a larger candidate pool.
