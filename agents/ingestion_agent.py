"""Pipeline: raw Reddit posts → entity extraction → chunking → embed → store."""

from __future__ import annotations

import json
import logging
import time

from llm.client import embed_texts, generate_json
from llm.prompts import ENTITY_EXTRACTION_PROMPT
import config
from storage.models import RedditPost, Comment, Chunk
from storage.qdrant_store import QdrantStore
from storage.graph_store import GraphStore
from data.chunker import chunk_posts_and_comments

logger = logging.getLogger(__name__)


class IngestionAgent:
    def __init__(self, qdrant: QdrantStore, graph: GraphStore) -> None:
        self._qdrant = qdrant
        self._graph = graph

    def _extract_entities_batch(self, posts: list[RedditPost]) -> list[RedditPost]:
        """Runs entity/topic/sentiment extraction in batches of ENTITY_BATCH_SIZE."""
        enriched: list[RedditPost] = []
        batch_size = config.ENTITY_BATCH_SIZE

        total_batches = (len(posts) + batch_size - 1) // batch_size
        for i in range(0, len(posts), batch_size):
            batch_num = i // batch_size + 1
            batch = posts[i : i + batch_size]
            print(
                f"  [LLM] Entity extraction batch {batch_num}/{total_batches} "
                f"({len(batch)} posts)...",
                flush=True,
            )
            posts_json = json.dumps(
                [
                    {
                        "post_id": p.id,
                        "title": p.title,
                        "body": p.body[:400] if p.body else "",
                    }
                    for p in batch
                ],
                ensure_ascii=False,
            )
            prompt = ENTITY_EXTRACTION_PROMPT.format(posts_json=posts_json)
            try:
                results = generate_json(prompt)
                if not isinstance(results, list):
                    raise ValueError("Expected list from LLM")
                result_map = {r["post_id"]: r for r in results if "post_id" in r}
                for post in batch:
                    meta = result_map.get(post.id, {})
                    post.topics = [t.lower() for t in meta.get("topics", []) if t][:6]
                    post.entities = [
                        {"name": e.get("name", ""), "type": e.get("type", "concept")}
                        for e in meta.get("entities", [])
                        if e.get("name")
                    ][:8]
                    post.sentiment = float(meta.get("sentiment", 0.0))
            except Exception as e:
                logger.warning("Entity extraction failed for batch %d-%d: %s", i, i + batch_size, e)

            enriched.extend(batch)

        return enriched

    def ingest(
        self,
        posts: list[RedditPost],
        comments: list[Comment],
        skip_existing: bool = True,
    ) -> dict:
        """Full ingestion pipeline. Returns {posts_ingested, chunks_stored, skipped}."""
        if not posts:
            return {"posts_ingested": 0, "chunks_stored": 0, "skipped": 0}

        existing_ids = self._qdrant.get_existing_post_ids() if skip_existing else set()
        new_posts = [p for p in posts if p.id not in existing_ids]
        skipped = len(posts) - len(new_posts)

        if not new_posts:
            logger.info("All %d posts already in store - nothing to ingest", len(posts))
            return {"posts_ingested": 0, "chunks_stored": 0, "skipped": skipped}

        print(
            f"\n[Ingest] {len(new_posts)} new posts to process "
            f"({skipped} already in store)",
            flush=True,
        )

        print("[Ingest] Step 1/4 - extracting entities via LLM...", flush=True)
        new_posts = self._extract_entities_batch(new_posts)

        new_post_ids = {p.id for p in new_posts}
        new_comments = [c for c in comments if c.post_id in new_post_ids]

        print("[Ingest] Step 2/4 - chunking posts and comments...", flush=True)
        chunks: list[Chunk] = chunk_posts_and_comments(new_posts, new_comments)
        print(f"  -> {len(chunks)} chunks created", flush=True)

        if not chunks:
            return {"posts_ingested": 0, "chunks_stored": 0, "skipped": skipped}

        texts = [c.text for c in chunks]
        eta_s = len(texts) * 0.65
        print(
            f"[Ingest] Step 3/4 - embedding {len(texts)} chunks via Gemini "
            f"(~{eta_s:.0f}s)...",
            flush=True,
        )
        embeddings = embed_texts(texts)

        print("[Ingest] Step 4/4 - storing in Qdrant + Kuzu graph...", flush=True)
        self._qdrant.upsert_chunks(chunks, embeddings)

        for post in new_posts:
            self._graph.add_post(post)

        print(
            f"[Ingest] Done - {len(new_posts)} posts -> {len(chunks)} chunks stored",
            flush=True,
        )
        logger.info(
            "Ingestion complete: %d posts -> %d chunks stored",
            len(new_posts), len(chunks),
        )
        return {
            "posts_ingested": len(new_posts),
            "chunks_stored": len(chunks),
            "skipped": skipped,
        }
