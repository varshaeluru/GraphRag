import os
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv(override=True)

# ── API Keys ─────────────────────────────────────────────────────────────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
REDDIT_CLIENT_ID: str = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET: str = os.getenv("REDDIT_CLIENT_SECRET", "")
REDDIT_USERNAME: str = os.getenv("REDDIT_USERNAME", "")
REDDIT_USER_AGENT: str = os.getenv("REDDIT_USER_AGENT", "GraphRAG-Research/1.0")

# ── Storage ──────────────────────────────────────────────────────────────────
DATA_DIR = "./data"
QDRANT_PATH = f"{DATA_DIR}/qdrant_db"
KUZU_PATH = f"{DATA_DIR}/kuzu_db"
os.makedirs(DATA_DIR, exist_ok=True)

# ── LLM ──────────────────────────────────────────────────────────────────────
GROQ_MODEL = "llama-3.3-70b-versatile"
GEMINI_MODEL = "models/gemini-2.5-flash"
EMBEDDING_MODEL = "models/gemini-embedding-2"
EMBEDDING_DIM = 3072

# ── Reddit scraping ──────────────────────────────────────────────────────────
POSTS_PER_QUERY = 25
COMMENTS_PER_POST = 8
REDDIT_DELAY = 1.0

# Three time windows give trend queries posts spread across recent / mid / long-term history.
TIME_WINDOW_CONFIGS = [
    {"label": "recent",    "praw_filter": "month",  "max_age_days": 30},
    {"label": "mid_term",  "praw_filter": "year",   "max_age_days": 180},
    {"label": "long_term", "praw_filter": "all",    "max_age_days": 730},
]

# ── RAG ──────────────────────────────────────────────────────────────────────
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K_RETRIEVE = 12
VECTOR_TOP_K = 15
GRAPH_TOP_K = 15
COVERAGE_THRESHOLD = 0.25     # below this → trigger a Reddit fetch

# ── Entity extraction ─────────────────────────────────────────────────────────
ENTITY_BATCH_SIZE = 8


# ── Temporal helpers ──────────────────────────────────────────────────────────

def quarter_label(ts: float) -> str:
    dt = datetime.fromtimestamp(ts)
    q = (dt.month - 1) // 3 + 1
    return f"Q{q}_{dt.year}"


def parse_time_range(expr: str) -> tuple[datetime, datetime]:
    """Converts natural language time expressions to (start, end) datetimes."""
    import re
    now = datetime.now()
    expr_l = expr.lower().strip()

    m = re.match(r"(?:last|past)\s+(\d+)\s+(day|week|month|year)s?", expr_l)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        days = {"day": 1, "week": 7, "month": 30, "year": 365}[unit] * n
        return now - timedelta(days=days), now

    m = re.match(r"q([1-4])\s*(\d{4})", expr_l)
    if m:
        q, yr = int(m.group(1)), int(m.group(2))
        start_m = (q - 1) * 3 + 1
        end_m = q * 3
        end_day = {1: 31, 2: 30, 3: 30, 4: 31}[q]
        return datetime(yr, start_m, 1), datetime(yr, end_m, end_day, 23, 59, 59)

    if "this year" in expr_l:
        return datetime(now.year, 1, 1), now
    if "this month" in expr_l:
        return datetime(now.year, now.month, 1), now
    if "6 months" in expr_l or "half year" in expr_l:
        return now - timedelta(days=180), now
    if "3 months" in expr_l or "quarter" in expr_l:
        return now - timedelta(days=90), now

    return now - timedelta(days=180), now
