# Conversational SHL Assessment Recommender

A stateless FastAPI service for selecting, comparing and refining assessments from the supplied 377-product catalogue. It combines BM25 and Chroma retrieval, reciprocal rank fusion, a model-based selector and explicit eligibility checks. [Design and evaluation](APPROACH.md) explains which changes improved the first shortlist.

## Run locally

Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` in your shell for the assignment gateway. The service reads `PORT` at container startup. The committed Chroma index is ready to use.

```bash
docker build -t shl-recommender .
docker run --rm -p 8000:8000 -e PORT=8000 -e OPENAI_API_KEY -e OPENAI_BASE_URL shl-recommender
```

For a Python environment, install the dependencies and run the same service from the repository root.

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Try a conversation

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"I need a short SQL knowledge test for junior analysts."}]}'
```

For follow-ups, append the returned `reply` as an assistant message and then the next user message. Send the complete history each time. See [the API contract](CONTRACT.md) for the response schema.

## Verify

```bash
./scripts/validate_submission.sh
python -m pip install pytest
python -m pytest -q tests
python -m eval.run_eval --mode replay
python -m eval.run_eval --mode sim
```

The validator requires Docker, curl, jq, Bash and SQLite or Python. The tests work offline. Both evaluation modes use gateway credits and report URL-based Recall@5 on the ten public cases. Replay sends scripted user turns. Simulation answers clarification questions from available user facts. Each stops at the first nonempty list.

| Public development run | First reference | Final reference | P95 latency |
|---|---:|---:|---:|
| Replay | 0.967 | 0.897 | 5.80 s |
| Simulated recruiter | 0.907 | 0.823 | 9.68 s |

These examples informed ranking choices. Scores may vary on new requests or repeated runs.

## Catalogue and index

The application uses `claude-haiku-5.5` and `text-embedding-3-small`. To regenerate the embedded Chroma directory from [the supplied catalogue](data/shl_product_catalog.json), run `python scripts/build_index.py` with gateway credentials set. Index rebuilding consumes embedding credits. If the dense index is unavailable, the service can still search with BM25.
