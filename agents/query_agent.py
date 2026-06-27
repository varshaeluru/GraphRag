"""Turns a raw user question into a structured QueryAnalysis object."""

from __future__ import annotations

import logging
from datetime import datetime

from llm.client import generate_json
from llm.prompts import QUERY_ANALYSIS_PROMPT, SUBREDDIT_DISCOVERY_PROMPT
import config
from storage.models import QueryAnalysis

logger = logging.getLogger(__name__)


class QueryAgent:

    def analyze(self, user_query: str) -> QueryAnalysis:
        prompt = QUERY_ANALYSIS_PROMPT.format(query=user_query)
        try:
            raw = generate_json(prompt)
        except Exception as e:
            logger.warning("Query analysis LLM call failed: %s", e)
            return self._fallback(user_query)

        intent = raw.get("intent", "factual_lookup")
        topics = raw.get("topics") or []
        entities = raw.get("entities") or []
        time_expr = raw.get("time_expression")
        compare_periods = raw.get("compare_periods")
        subreddits = raw.get("subreddits") or []

        start_ts, end_ts = None, None
        if time_expr:
            try:
                start_dt, end_dt = config.parse_time_range(time_expr)
                start_ts = start_dt.timestamp()
                end_ts = end_dt.timestamp()
            except Exception as e:
                logger.warning("Time range parse failed for '%s': %s", time_expr, e)

        compare_ts_pairs: list[str] | None = None
        if compare_periods and len(compare_periods) == 2:
            compare_ts_pairs = compare_periods

        analysis = QueryAnalysis(
            original_query=user_query,
            intent=intent,
            topics=[t.lower() for t in topics if t],
            entities=[str(e) for e in entities if e],
            time_expression=time_expr,
            start_ts=start_ts,
            end_ts=end_ts,
            compare_periods=compare_ts_pairs,
            subreddits=[s.strip() for s in subreddits if s],
        )

        logger.info(
            "QueryAnalysis: intent=%s, topics=%s, time=%s",
            analysis.intent, analysis.topics[:3], analysis.time_expression,
        )
        return analysis

    def suggest_subreddits(self, analysis: QueryAnalysis) -> list[str]:
        if analysis.subreddits:
            return analysis.subreddits
        prompt = SUBREDDIT_DISCOVERY_PROMPT.format(
            query=analysis.original_query,
            topics=", ".join(analysis.topics[:5]),
        )
        try:
            raw = generate_json(prompt)
            return raw.get("subreddits", [])[:5]
        except Exception:
            return ["all"]

    @staticmethod
    def _fallback(query: str) -> QueryAnalysis:
        words = [w.lower() for w in query.split() if len(w) > 3]
        return QueryAnalysis(
            original_query=query,
            intent="factual_lookup",
            topics=words[:5],
            entities=[],
        )
