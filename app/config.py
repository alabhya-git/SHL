"""Runtime configuration. Only OPENAI_API_KEY, OPENAI_BASE_URL and PORT are read."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "data" / "shl_product_catalog.json"
INDEX_DIR = ROOT / "index" / "chroma"
COLLECTION = "shl_catalog"

CHAT_MODEL = "claude-haiku-5.5"
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536

LLM_TIMEOUT_S = 11.0
EMBED_TIMEOUT_S = 4.0
REQUEST_DEADLINE_S = 24.0


def api_key() -> str:
    return os.environ.get("OPENAI_API_KEY", "")


def base_url() -> str:
    return os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
