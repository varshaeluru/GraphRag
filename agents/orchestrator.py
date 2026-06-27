"""Orchestrator — wires together all agents for a single user query."""

from __future__ import annotations

import logging

import config
from agents.query_agent import QueryAgent
from agents.data_agent import DataAgent
from agents.ingestion_agent import IngestionAgent
from agents.answer_agent import AnswerAgent
from retrieval.hybrid import HybridRetriever
from storage.qdrant_store import QdrantStore
from storage.graph_store import GraphStore
from storage.models import Answer

logger = logging.getLogger(__name__)


class Orchestrator:
    def __init__(self) -> None:
        self._qdrant = QdrantStore()
        self._graph = GraphStore()
        self._query_agent = QueryAgent()
        self._data_agent = DataAgent()
        self._ingestion_agent = IngestionAgent(self._qdrant, self._graph)
        self._answer_agent = AnswerAgent()
        self._retriever = HybridRetriever(self._qdrant, self._graph)
        logger.info(
            "Orchestrator ready. Qdrant has %d chunks, Graph has %d posts.",
            self._qdrant.count(),
            self._graph.count_posts(),
        )

    def handle_query(self, user_query: str, progress_callback=None) -> Answer:
        """Entry point for every user message. Returns a populated Answer."""
        def cb(msg: str):
            if progress_callback:
                progress_callback(msg)
            logger.info(msg)

        cb("Analysing query...")
        analysis = self._query_agent.analyze(user_query)

        cb("Checking knowledge base coverage...")
        coverage = self._retriever.check_coverage(analysis)
        logger.info("Coverage score: %.2f (threshold: %.2f)", coverage, config.COVERAGE_THRESHOLD)

        fetched_new = False
        new_count = 0

        # Time-filtered coverage always returns 0 for historical windows we haven't scraped yet,
        # causing comparison/trend queries to re-fetch even when we already have the data.
        is_trend_or_time = (
            analysis.intent in ("trend_analysis", "comparison")
            or (analysis.time_expression is not None and analysis.intent != "factual_lookup")
        )
        if is_trend_or_time:
            coverage_no_time = self._qdrant.check_coverage(
                topics=analysis.topics or [analysis.original_query],
                start_ts=None,
                end_ts=None,
            )
            force_fetch = coverage_no_time < config.COVERAGE_THRESHOLD
            logger.info(
                "Trend/time query — coverage without time filter: %.2f (force_fetch=%s)",
                coverage_no_time, force_fetch,
            )
        else:
            force_fetch = False

        if is_trend_or_time:
            should_fetch = force_fetch
            reason = "no relevant data in DB"
        else:
            should_fetch = coverage < config.COVERAGE_THRESHOLD
            reason = f"coverage low ({coverage:.0%})"

        if should_fetch:
            cb(f"Fetching from Reddit ({reason})...")
            suggested_subs = self._query_agent.suggest_subreddits(analysis)
            posts, comments = self._data_agent.fetch_for_query(analysis, suggested_subs)
            if posts:
                cb(f"Got {len(posts)} new posts. Extracting entities & storing...")
                stats = self._ingestion_agent.ingest(posts, comments)
                fetched_new = True
                new_count = stats["posts_ingested"]
                cb(f"Stored {stats['chunks_stored']} new chunks.")
            else:
                cb("No new posts found on Reddit for this topic.")

        cb("Retrieving relevant discussions...")

        if analysis.intent == "comparison" and analysis.compare_periods and len(analysis.compare_periods) == 2:
            p1_start, p1_end = config.parse_time_range(analysis.compare_periods[0])
            p2_start, p2_end = config.parse_time_range(analysis.compare_periods[1])

            p1_results = self._retriever.retrieve_for_period(
                analysis, p1_start.timestamp(), p1_end.timestamp(), top_k=8
            )
            p2_results = self._retriever.retrieve_for_period(
                analysis, p2_start.timestamp(), p2_end.timestamp(), top_k=8
            )

            # If both windows return nothing, fall back to time-agnostic retrieval.
            # Split by actual post timestamp so each half represents a distinct time slice.
            if not p1_results and not p2_results:
                logger.warning(
                    "Comparison: both period-filtered retrievals returned 0 results "
                    "(periods: %s / %s). Splitting time-agnostic fallback by timestamp.",
                    analysis.compare_periods[0], analysis.compare_periods[1],
                )
                fallback = self._retriever.retrieve(analysis, top_k=16)
                if fallback:
                    fallback_sorted = sorted(fallback, key=lambda r: r.timestamp)
                    mid = max(1, len(fallback_sorted) // 2)
                    # Older posts → p2 (earlier period), newer posts → p1 (later period)
                    p2_results = fallback_sorted[:mid]
                    p1_results = fallback_sorted[mid:]

            all_results = p1_results + p2_results
            cb(f"Found {len(p1_results)} + {len(p2_results)} results across two periods. Generating answer...")
            answer = self._answer_agent.generate(
                user_query, analysis, all_results, p1_results, p2_results
            )
        else:
            results = self._retriever.retrieve(analysis, top_k=config.TOP_K_RETRIEVE)

            # Sort chronologically for trend queries so the LLM sees an actual timeline.
            if analysis.intent == "trend_analysis" and results:
                results = sorted(results, key=lambda r: r.timestamp)

            cb(f"Retrieved {len(results)} relevant discussions. Generating answer...")
            answer = self._answer_agent.generate(user_query, analysis, results)

        answer.fetched_new_data = fetched_new
        answer.new_posts_count = new_count
        return answer

    def get_stats(self) -> dict:
        return {
            "chunks_in_vector_db": self._qdrant.count(),
            "posts_in_graph": self._graph.count_posts(),
        }
