"""FastAPI service: GET /health, POST /chat."""
from __future__ import annotations

import logging
import time

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .agent import Agent
from .bm25 import BM25Index
from .catalog import load_catalog
from .dense import DenseIndex
from .retrieval import HybridRetriever
from .schemas import ChatRequest, ChatResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("shl.api")

catalog = load_catalog()
bm25 = BM25Index(catalog)
dense = DenseIndex()
agent = Agent(catalog, bm25, HybridRetriever(catalog, bm25, dense))
app = FastAPI(title="SHL Assessment Recommender", version="1.0.0")


@app.exception_handler(RequestValidationError)
async def _bad_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": "invalid request: messages must be a non-empty list ending with a user turn"})


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    t0 = time.perf_counter()
    resp = await agent.respond(req.messages)
    log.info("chat turns=%d recs=%d end=%s latency=%.2fs", len(req.messages), len(resp.recommendations),
             resp.end_of_conversation, time.perf_counter() - t0)
    return resp
