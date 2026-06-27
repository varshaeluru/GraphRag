"""Hybrid retrieval: Qdrant vector search + Kuzu graph traversal, fused via RRF."""

from __future__ import annotations

import logging
from datetime import datetime

from llm.client import embed_query
from storage.qdrant_store import QdrantStore
from storage.graph_store import GraphStore
from storage.models import QueryAnalysis, RetrievalResult

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    result_lists: list[list[RetrievalResult]],
    k: int = 60,
) -> list[RetrievalResult]:
    """Merge N ranked lists using RRF. Items appearing in multiple lists get a score boost."""
    scores: dict[str, float] = {}
    items: dict[str, RetrievalResult] = {}

    for result_list in result_lists:
        for rank, item in enumerate(result_list):
            key = item.post_id
            if not key:
                continue
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            if key not in items or item.relevance_score > items[key].relevance_score:
                items[key] = item

    ranked = sorted(items.keys(), key=lambda k_: scores[k_], reverse=True)
    result = []
    for key in ranked:
        item = items[key]
        item.relevance_score = scores[key]
        result.append(item)

    return result


class HybridRetriever:
    def __init__(self, qdrant: QdrantStore, graph: GraphStore) -> None:
        self._qdrant = qdrant
        self._graph = graph

    def retrieve(
        self,
        analysis: QueryAnalysis,
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        top_k = top_k or 10
        start_ts = analysis.start_ts
        end_ts = analysis.end_ts

        # For trend analysis we want posts from all time — the LLM reasons about
        # temporal change from the timestamps in each post header.
        if analysis.intent == "trend_analysis":
            start_ts = None
            end_ts = None

        query_vec = embed_query(analysis.original_query)
        vector_results = self._qdrant.search(
            query_vector=query_vec,
            top_k=15,
            start_ts=start_ts,
            end_ts=end_ts,
            subreddits=analysis.subreddits or None,
        )

        query_words = [w.lower() for w in analysis.original_query.split() if len(w) >= 4]
        base_terms = list(dict.fromkeys(analysis.topics + analysis.entities + query_words[:3]))

        # Expand search terms using CO_OCCURS edges — picks up related topics the
        # query didn't explicitly mention (e.g. "deepseek" → "reasoning", "benchmark").
        related = self._graph.get_related_topics(base_terms[:3], top_k=3)
        co_occur_terms = [r["topic"] for r in related if r["co_count"] >= 2]
        search_terms = list(dict.fromkeys(base_terms + co_occur_terms))
        if co_occur_terms:
            logger.debug("CO_OCCURS expansion: %s -> +%s", base_terms[:3], co_occur_terms)

        graph_results = self._graph.search_by_topic(
            topics=search_terms,
            start_ts=start_ts,
            end_ts=end_ts,
            top_k=15,
        )

        fused = reciprocal_rank_fusion([vector_results, graph_results])

        vec_pids = {r.post_id for r in vector_results}
        graph_pids = {r.post_id for r in graph_results}
        for item in fused:
            if item.post_id in vec_pids and item.post_id in graph_pids:
                item.source = "both"
            elif item.post_id in graph_pids:
                item.source = "graph"

        logger.info(
            "Hybrid retrieval: %d vector + %d graph → %d fused (showing %d)",
            len(vector_results), len(graph_results), len(fused), min(top_k, len(fused)),
        )
        return fused[:top_k]

    def retrieve_for_period(
        self,
        analysis: QueryAnalysis,
        start_ts: float,
        end_ts: float,
        top_k: int = 10,
    ) -> list[RetrievalResult]:
        overridden = analysis.model_copy(update={"start_ts": start_ts, "end_ts": end_ts})
        return self.retrieve(overridden, top_k=top_k)

    def check_coverage(self, analysis: QueryAnalysis) -> float:
        return self._qdrant.check_coverage(
            topics=analysis.topics or [analysis.original_query],
            start_ts=analysis.start_ts,
            end_ts=analysis.end_ts,
        )
