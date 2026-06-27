"""Synthesises a cited analyst-quality answer from retrieved Reddit posts."""

from __future__ import annotations

import logging
from datetime import datetime

from llm.client import generate
from llm.prompts import ANSWER_PROMPT, COMPARISON_PROMPT
from storage.models import QueryAnalysis, RetrievalResult, Answer

logger = logging.getLogger(__name__)

_MAX_CONTEXT_CHARS = 8000


class AnswerAgent:
    def generate(
        self,
        query: str,
        analysis: QueryAnalysis,
        results: list[RetrievalResult],
        period1_results: list[RetrievalResult] | None = None,
        period2_results: list[RetrievalResult] | None = None,
    ) -> Answer:
        if not results and not period1_results:
            return Answer(
                text=(
                    "Reddit was searched for this topic but no matching posts were found. "
                    "Try rephrasing the query with more specific keywords."
                ),
                sources=[],
                query_analysis=analysis,
            )

        if (
            analysis.intent == "comparison"
            and period1_results is not None
            and period2_results is not None
            and analysis.compare_periods
            and len(analysis.compare_periods) == 2
        ):
            return self._generate_comparison(query, analysis, period1_results, period2_results)

        return self._generate_standard(query, analysis, results)

    def _generate_standard(
        self,
        query: str,
        analysis: QueryAnalysis,
        results: list[RetrievalResult],
    ) -> Answer:
        context = self._format_context(results)
        time_range = self._format_time_range(analysis)

        prompt = ANSWER_PROMPT.format(
            query=query,
            intent=analysis.intent,
            time_range=time_range,
            topics=", ".join(analysis.topics[:6]) if analysis.topics else "general",
            context=context,
        )

        try:
            text = generate(prompt, temperature=0.4, max_tokens=4096)
        except Exception as e:
            logger.error("Answer generation failed: %s", e)
            text = self._fallback_answer(query, results)

        return Answer(text=text, sources=results[:8], query_analysis=analysis)

    def _generate_comparison(
        self,
        query: str,
        analysis: QueryAnalysis,
        period1_results: list[RetrievalResult],
        period2_results: list[RetrievalResult],
    ) -> Answer:
        topic = " + ".join(analysis.topics[:3]) or analysis.original_query
        p1_label = analysis.compare_periods[0]
        p2_label = analysis.compare_periods[1]

        prompt = COMPARISON_PROMPT.format(
            topic=topic,
            period1_label=p1_label,
            period2_label=p2_label,
            period1_context=self._format_context(period1_results),
            period2_context=self._format_context(period2_results),
        )

        try:
            text = generate(prompt, temperature=0.4, max_tokens=4096)
        except Exception as e:
            logger.error("Comparison generation failed: %s", e)
            text = self._fallback_answer(query, period1_results + period2_results)

        return Answer(
            text=text,
            sources=period1_results[:4] + period2_results[:4],
            query_analysis=analysis,
        )

    @staticmethod
    def _format_context(results: list[RetrievalResult], max_chars: int = _MAX_CONTEXT_CHARS) -> str:
        parts: list[str] = []
        total = 0
        for r in results:
            dt = datetime.fromtimestamp(r.timestamp).strftime("%Y-%m-%d") if r.timestamp else ""
            dt_part = f" | {dt}" if dt else ""
            header = f"r/{r.subreddit} | u/{r.author}{dt_part}"
            body = f"Title: {r.title}\n{r.text[:600]}"
            entry = f"{header}\n{body}\n"
            if total + len(entry) > max_chars:
                break
            parts.append(entry)
            total += len(entry)
        return "\n---\n".join(parts) if parts else "(no context available)"

    @staticmethod
    def _format_time_range(analysis: QueryAnalysis) -> str:
        if analysis.time_expression:
            return analysis.time_expression
        if analysis.start_ts and analysis.end_ts:
            s = datetime.fromtimestamp(analysis.start_ts).strftime("%Y-%m-%d")
            e = datetime.fromtimestamp(analysis.end_ts).strftime("%Y-%m-%d")
            return f"{s} to {e}"
        return "all available data"

    @staticmethod
    def _fallback_answer(query: str, results: list[RetrievalResult]) -> str:
        if not results:
            return "No relevant data found for your query."
        titles = [f"- {r.title} (r/{r.subreddit})" for r in results[:5]]
        return (
            f"Found {len(results)} relevant Reddit discussions for: \"{query}\"\n\n"
            "Top results:\n" + "\n".join(titles)
        )
