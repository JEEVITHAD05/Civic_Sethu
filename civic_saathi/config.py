from __future__ import annotations

import math
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_CLOUDFLARE_MODEL = "@cf/google/gemma-4-26b-a4b-it"

AI_PROVIDER = os.getenv("AI_PROVIDER", "cloudflare").strip().lower() or "cloudflare"
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
CLOUDFLARE_MODEL = (
    os.getenv("CLOUDFLARE_MODEL", DEFAULT_CLOUDFLARE_MODEL).strip()
    or DEFAULT_CLOUDFLARE_MODEL
)
CLOUDFLARE_NORMALIZER_MODEL = (
    os.getenv("CLOUDFLARE_NORMALIZER_MODEL", CLOUDFLARE_MODEL).strip()
    or CLOUDFLARE_MODEL
)
CLOUDFLARE_ANSWER_MODEL = (
    os.getenv("CLOUDFLARE_ANSWER_MODEL", CLOUDFLARE_MODEL).strip()
    or CLOUDFLARE_MODEL
)
CLOUDFLARE_EMBEDDING_MODEL = (
    os.getenv("CLOUDFLARE_EMBEDDING_MODEL", "@cf/baai/bge-m3").strip()
    or "@cf/baai/bge-m3"
)
CLOUDFLARE_ENABLE_THINKING = (
    os.getenv("CLOUDFLARE_ENABLE_THINKING", "false").strip().lower()
    in {"1", "true", "yes"}
)
RETRIEVAL_MODE = (
    os.getenv("CIVICSAATHI_RETRIEVAL_MODE", "hybrid").strip().lower()
    or "hybrid"
)
HYBRID_CANDIDATE_DEPTH = 14
HYBRID_RRF_CONSTANT = 60

try:
    LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "45.0"))
except ValueError as exc:
    raise ValueError("LLM_TIMEOUT_SECONDS must be a positive number.") from exc

if not (0 < LLM_TIMEOUT_SECONDS < math.inf):
    raise ValueError("LLM_TIMEOUT_SECONDS must be a finite positive number.")

BM25_CANDIDATE_DEPTH = 5

# Configure with CIVICSAATHI_BM25_MIN_SCORE. The default 1.0 is provisional:
# calibrate it against the verified corpus before enabling citizen answers.
try:
    BM25_MIN_SCORE = float(os.getenv("CIVICSAATHI_BM25_MIN_SCORE", "1.0"))
except ValueError as exc:
    raise ValueError("CIVICSAATHI_BM25_MIN_SCORE must be a non-negative number.") from exc

if not 0 <= BM25_MIN_SCORE < float("inf"):
    raise ValueError("CIVICSAATHI_BM25_MIN_SCORE must be a finite non-negative number.")
