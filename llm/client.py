"""LLM client — Groq (llama-3.3-70b) primary, Gemini 2.5 Flash fallback. Gemini also handles all embeddings."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

import config

logger = logging.getLogger(__name__)

_groq_client = None
_groq_key_used: str = ""
_gemini_client = None
_gemini_key_used: str = ""


def _get_groq():
    global _groq_client, _groq_key_used
    import os; key = os.environ.get("GROQ_API_KEY", "") or config.GROQ_API_KEY
    if not key:
        raise ValueError("GROQ_API_KEY not set in .env")
    if _groq_client is None or key != _groq_key_used:
        from groq import Groq
        _groq_client = Groq(api_key=key)
        _groq_key_used = key
        logger.info("Groq client (re)created — key prefix: %s...", key[:8])
    return _groq_client


def _get_gemini():
    global _gemini_client, _gemini_key_used
    import os; key = os.environ.get("GEMINI_API_KEY", "") or config.GEMINI_API_KEY
    if not key:
        raise ValueError("GEMINI_API_KEY not set in .env")
    if _gemini_client is None or key != _gemini_key_used:
        from google import genai
        _gemini_client = genai.Client(api_key=key)
        _gemini_key_used = key
        logger.info("Gemini client (re)created — key prefix: %s...", key[:8])
    return _gemini_client


def _generate_groq(prompt: str, temperature: float, max_tokens: int) -> str:
    client = _get_groq()
    resp = client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content


def _generate_gemini(prompt: str, temperature: float, max_tokens: int) -> str:
    from google.genai import types
    client = _get_gemini()
    cfg = types.GenerateContentConfig(
        temperature=temperature,
        max_output_tokens=max_tokens,
    )
    resp = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=prompt,
        config=cfg,
    )
    return resp.text


def generate(prompt: str, temperature: float = 0.3, max_tokens: int = 4096) -> str:
    """Tries Groq first; falls back to Gemini on rate-limit or error."""
    if config.GROQ_API_KEY:
        try:
            text = _generate_groq(prompt, temperature, max_tokens)
            logger.debug("Generated via Groq (%d chars)", len(text))
            return text
        except Exception as e:
            err = str(e).lower()
            if "rate" in err or "limit" in err or "quota" in err or "429" in err:
                logger.warning("Groq rate-limited, falling back to Gemini")
            else:
                logger.warning("Groq failed (%s), falling back to Gemini", e)

    if config.GEMINI_API_KEY:
        for attempt in range(3):
            try:
                text = _generate_gemini(prompt, temperature, max_tokens)
                logger.debug("Generated via Gemini fallback (%d chars)", len(text))
                return text
            except Exception as e:
                err = str(e)
                if ("503" in err or "UNAVAILABLE" in err) and attempt < 2:
                    wait = 30 * (attempt + 1)
                    logger.warning("Gemini 503 on attempt %d, waiting %ds...", attempt + 1, wait)
                    time.sleep(wait)
                else:
                    raise

    raise RuntimeError("No LLM available — set GROQ_API_KEY and/or GEMINI_API_KEY in .env")


def generate_json(prompt: str, temperature: float = 0.1) -> Any:
    full_prompt = prompt + "\n\nReturn ONLY valid JSON — no markdown, no code fences, no explanation."
    raw = generate(full_prompt, temperature=temperature)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE)
    return json.loads(cleaned)


# Embedding helpers — always use Gemini (Groq has no embedding API).
# Free tier: 100 req/min. We pace at ~0.65s/request to stay safely under.

_EMBED_PAUSE   = 0.65
_EMBED_RETRIES = 8
_503_WAIT      = 30


def _parse_retry_delay(err: Exception) -> float:
    m = re.search(r"(\d+)(?:\.\d+)?\s*s", str(err), re.IGNORECASE)
    return float(m.group(1)) + 3 if m else 65.0


def _embed_one(client, text: str, task_type: str) -> list[float]:
    from google.genai import types
    for attempt in range(_EMBED_RETRIES):
        try:
            result = client.models.embed_content(
                model=config.EMBEDDING_MODEL,
                contents=text,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            return list(result.embeddings[0].values)
        except Exception as e:
            err = str(e)
            if "429" in err or "RESOURCE_EXHAUSTED" in err:
                wait = _parse_retry_delay(e)
                print(f"  [429] Rate limit. Waiting {wait:.0f}s (attempt {attempt+1}/{_EMBED_RETRIES})...", flush=True)
                time.sleep(wait)
            elif "503" in err or "UNAVAILABLE" in err:
                wait = _503_WAIT * (attempt + 1)
                print(f"  [503] Gemini overloaded. Waiting {wait}s (attempt {attempt+1}/{_EMBED_RETRIES})...", flush=True)
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Gemini embedding failed after {_EMBED_RETRIES} retries")


def embed_texts(texts: list[str]) -> list[list[float]]:
    client = _get_gemini()
    total = len(texts)
    embeddings: list[list[float]] = []
    for i, text in enumerate(texts):
        if i == 0 or (i + 1) % 10 == 0 or i + 1 == total:
            print(f"  [Embed] {i+1}/{total}...", flush=True)
        embeddings.append(_embed_one(client, text, "RETRIEVAL_DOCUMENT"))
        if i < total - 1:
            time.sleep(_EMBED_PAUSE)
    return embeddings


def embed_query(text: str) -> list[float]:
    client = _get_gemini()
    return _embed_one(client, text, "RETRIEVAL_QUERY")
