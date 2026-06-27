"""Qdrant vector store — local file mode, persists to ./data/qdrant_db/."""

from __future__ import annotations

import uuid
import logging
from datetime import datetime

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    PointStruct,
    Range,
    VectorParams,
    MatchAny,
)

import config
from storage.models import Chunk, RetrievalResult

logger = logging.getLogger(__name__)

COLLECTION = "reddit_intelligence"


class QdrantStore:
    def __init__(self) -> None:
        self._client = QdrantClient(path=config.QDRANT_PATH)
        self._ensure_collection()
        logger.info("QdrantStore ready at %s", config.QDRANT_PATH)

    def _ensure_collection(self) -> None:
        existing = [c.name for c in self._client.get_collections().collections]
        if COLLECTION not in existing:
            self._client.create_collection(
                collection_name=COLLECTION,
                vectors_config=VectorParams(size=config.EMBEDDING_DIM, distance=Distance.COSINE),
            )
            logger.info("Created Qdrant collection '%s'", COLLECTION)

    def upsert_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        points: list[PointStruct] = []
        for chunk, vec in zip(chunks, embeddings):
            qid = str(uuid.UUID(chunk.chunk_id)) if self._is_uuid(chunk.chunk_id) else str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
            points.append(
                PointStruct(
                    id=qid,
                    vector=vec,
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "post_id": chunk.post_id,
                        "text": chunk.text,
                        "title": chunk.title,
                        "author": chunk.author,
                        "subreddit": chunk.subreddit,
                        "timestamp": chunk.timestamp,
                        "score": chunk.score,
                        "url": chunk.url,
                        "time_window": chunk.time_window,
                        "chunk_index": chunk.chunk_index,
                        "total_chunks": chunk.total_chunks,
                        "content_type": chunk.content_type,
                        "topics": chunk.topics,
                        "entities": chunk.entities,
                        "sentiment": chunk.sentiment,
                    },
                )
            )
        self._client.upsert(collection_name=COLLECTION, points=points)
        logger.debug("Upserted %d chunks into Qdrant", len(points))

    @staticmethod
    def _is_uuid(s: str) -> bool:
        try:
            uuid.UUID(s)
            return True
        except ValueError:
            return False

    def search(
        self,
        query_vector: list[float],
        top_k: int = 15,
        start_ts: float | None = None,
        end_ts: float | None = None,
        subreddits: list[str] | None = None,
        score_threshold: float = 0.50,
    ) -> list[RetrievalResult]:
        """Cosine search with optional time-range and subreddit filters.

        Default threshold 0.50 separates on-topic (0.50+) from noise (0.35–0.49)
        for Gemini's 3072-dim embeddings. Pass 0.0 to disable.
        """
        conditions: list[FieldCondition] = []
        if start_ts is not None and end_ts is not None:
            conditions.append(FieldCondition(key="timestamp", range=Range(gte=start_ts, lte=end_ts)))
        if subreddits:
            conditions.append(FieldCondition(key="subreddit", match=MatchAny(any=subreddits)))

        qfilter = Filter(must=conditions) if conditions else None
        kwargs: dict = dict(
            collection_name=COLLECTION,
            query=query_vector,
            query_filter=qfilter,
            limit=top_k,
            with_payload=True,
        )
        if score_threshold > 0:
            kwargs["score_threshold"] = score_threshold
        response = self._client.query_points(**kwargs)
        return [self._hit_to_result(h) for h in response.points]

    @staticmethod
    def _hit_to_result(hit) -> RetrievalResult:
        p = hit.payload
        return RetrievalResult(
            chunk_id=p.get("chunk_id", ""),
            text=p.get("text", ""),
            post_id=p.get("post_id", ""),
            title=p.get("title", ""),
            author=p.get("author", ""),
            subreddit=p.get("subreddit", ""),
            timestamp=p.get("timestamp", 0.0),
            score=p.get("score", 0),
            url=p.get("url", ""),
            time_window=p.get("time_window", ""),
            topics=p.get("topics", []),
            entities=p.get("entities", []),
            sentiment=p.get("sentiment", 0.0),
            relevance_score=hit.score,
            source="vector",
        )

    def count(self) -> int:
        return self._client.get_collection(COLLECTION).points_count

    def check_coverage(
        self,
        topics: list[str],
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> float:
        """Returns 0.0–1.0 indicating how well the DB covers these topics.

        Uses score_threshold=0.55 (lower than retrieval's 0.50) to avoid false
        coverage misses — relevant posts often score 0.55–0.69 and shouldn't
        cause a redundant Reddit fetch.
        """
        if self.count() == 0:
            return 0.0
        from llm.client import embed_query

        # Strip generic words; fall back to len>=3 if nothing meaningful survives.
        _GENERIC = {"best", "good", "bad", "top", "most", "ever", "now", "kids", "right",
                    "like", "just", "many", "some", "more", "less", "great", "real", "true"}
        useful = [t for t in topics if len(t) >= 4 and t.lower() not in _GENERIC]
        if not useful:
            useful = [t for t in topics if len(t) >= 3]
        if not useful:
            return 0.0

        total_hits = 0
        for topic in useful[:3]:
            vec = embed_query(topic)
            hits = self.search(vec, top_k=5, start_ts=start_ts, end_ts=end_ts,
                               score_threshold=0.55)
            total_hits += len(hits)
        return min(1.0, total_hits / max(1, len(useful[:3]) * 5))

    def get_existing_post_ids(self) -> set[str]:
        ids: set[str] = set()
        offset = None
        while True:
            response = self._client.scroll(
                collection_name=COLLECTION,
                scroll_filter=None,
                limit=1000,
                offset=offset,
                with_payload=["post_id"],
            )
            if isinstance(response, tuple):
                results, offset = response
            else:
                results = response.points
                offset = None
            for r in results:
                pid = (r.payload or {}).get("post_id")
                if pid:
                    ids.add(pid)
            if offset is None:
                break
        return ids
