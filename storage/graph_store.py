"""
Kuzu graph store. Schema v3_temporal.

Nodes: Post, Author, Subreddit, Topic, Entity  (all carry first_seen_ts / last_seen_ts)
Edges: AUTHORED, IN_SUBREDDIT, DISCUSSES, MENTIONS, CO_OCCURS  (all carry timestamp)

CO_OCCURS connects two Topics when they appear in the same post. Edge count acts
as co-occurrence weight, enabling "what topics cluster around X?" traversals.
"""

from __future__ import annotations

import logging
import os
import shutil
from typing import Any

import kuzu

import config
from storage.models import RedditPost, RetrievalResult

logger = logging.getLogger(__name__)

# Bump this whenever the schema changes — triggers an auto-wipe + rebuild.
_SCHEMA_VERSION = "v3_temporal"


class GraphStore:
    # kuzu 0.11+ is single-file storage. Version is tracked in a sibling .ver file
    # so it's never inside a path kuzu tries to treat as a database directory.
    _VER_FILE: str = config.KUZU_PATH + ".ver"

    def __init__(self) -> None:
        self._db: kuzu.Database | None = None
        self._conn: kuzu.Connection | None = None
        migrated = self._clear_if_stale()
        self._db = kuzu.Database(config.KUZU_PATH)
        self._conn = kuzu.Connection(self._db)
        self._init_schema()
        self._write_schema_version()
        if migrated:
            self._rebuild_from_qdrant()
        logger.info("GraphStore (Kuzu) ready at %s", config.KUZU_PATH)

    def _clear_if_stale(self) -> bool:
        """Wipes the DB if the schema version doesn't match. Returns True when wiped."""
        old_ver = ""
        if os.path.exists(self._VER_FILE):
            try:
                with open(self._VER_FILE) as f:
                    old_ver = f.read().strip()
            except Exception:
                pass

        if old_ver == _SCHEMA_VERSION:
            # Guard against legacy runs that accidentally created kuzu_db as a directory.
            if os.path.isdir(config.KUZU_PATH):
                self._remove_kuzu_files()
            return False

        self._remove_kuzu_files()

        if old_ver:
            print(
                f"\n[GraphDB] Schema upgraded ({old_ver} -> {_SCHEMA_VERSION}).\n"
                f"  Rebuilding from Qdrant — no re-scraping needed.\n",
                flush=True,
            )
        return True

    @staticmethod
    def _remove_kuzu_files() -> None:
        # Must delete kuzu_db AND kuzu_db.wal together — an orphaned WAL replays
        # against missing tables and causes an IndexError on next startup.
        base = config.KUZU_PATH
        parent = os.path.dirname(base) or "."
        stem = os.path.basename(base)
        for name in os.listdir(parent):
            if name == stem or name.startswith(stem + "."):
                try:
                    full = os.path.join(parent, name)
                    if os.path.isfile(full):
                        os.remove(full)
                    elif os.path.isdir(full):
                        shutil.rmtree(full, ignore_errors=True)
                except Exception:
                    pass

    def _write_schema_version(self) -> None:
        try:
            with open(self._VER_FILE, "w") as f:
                f.write(_SCHEMA_VERSION)
        except Exception as e:
            logger.warning("Could not write schema version file: %s", e)

    def _init_schema(self) -> None:
        stmts = [
            """CREATE NODE TABLE IF NOT EXISTS Post(
                id STRING, title STRING, body STRING,
                author STRING, subreddit STRING,
                score INT64, timestamp DOUBLE, url STRING,
                time_window STRING, sentiment DOUBLE,
                PRIMARY KEY(id)
            )""",
            # first_seen_ts / last_seen_ts bracket an author's activity window
            """CREATE NODE TABLE IF NOT EXISTS Author(
                username STRING,
                first_seen_ts DOUBLE, last_seen_ts DOUBLE, total_posts INT64,
                PRIMARY KEY(username)
            )""",
            """CREATE NODE TABLE IF NOT EXISTS Subreddit(
                name STRING,
                first_seen_ts DOUBLE, last_seen_ts DOUBLE,
                PRIMARY KEY(name)
            )""",
            # mention_count tracks how often a topic recurs across the corpus
            """CREATE NODE TABLE IF NOT EXISTS Topic(
                name STRING,
                first_seen_ts DOUBLE, last_seen_ts DOUBLE, mention_count INT64,
                PRIMARY KEY(name)
            )""",
            """CREATE NODE TABLE IF NOT EXISTS Entity(
                name STRING, entity_type STRING,
                first_seen_ts DOUBLE, last_seen_ts DOUBLE,
                PRIMARY KEY(name)
            )""",
            "CREATE REL TABLE IF NOT EXISTS AUTHORED(FROM Author TO Post, timestamp DOUBLE)",
            "CREATE REL TABLE IF NOT EXISTS IN_SUBREDDIT(FROM Post TO Subreddit, timestamp DOUBLE)",
            "CREATE REL TABLE IF NOT EXISTS DISCUSSES(FROM Post TO Topic, confidence DOUBLE, sentiment DOUBLE, timestamp DOUBLE)",
            "CREATE REL TABLE IF NOT EXISTS MENTIONS(FROM Post TO Entity, timestamp DOUBLE, sentiment DOUBLE)",
            # Multiple CO_OCCURS edges are intentional — edge count = co-occurrence frequency.
            "CREATE REL TABLE IF NOT EXISTS CO_OCCURS(FROM Topic TO Topic, timestamp DOUBLE)",
        ]
        for s in stmts:
            try:
                self._conn.execute(s)
            except Exception as e:
                if "already exists" not in str(e).lower():
                    logger.warning("Schema stmt warning: %.60s | %s", s, e)

    def _rebuild_from_qdrant(self) -> None:
        """Reconstructs the graph from Qdrant payloads after a schema migration.

        Only processes chunk_index=0 per post — that chunk carries the complete
        per-post metadata (topics, entities, sentiment). Later chunks are text-only.
        """
        try:
            from qdrant_client import QdrantClient
            from storage.models import RedditPost
            _COLL = "reddit_intelligence"

            client = QdrantClient(path=config.QDRANT_PATH)
            try:
                total = client.get_collection(_COLL).points_count
            except Exception:
                return

            if not total:
                return

            print(f"[GraphDB] Rebuilding graph from {total} Qdrant chunks...", flush=True)
            added = 0
            offset = None

            while True:
                response = client.scroll(
                    collection_name=_COLL,
                    scroll_filter=None,
                    limit=500,
                    offset=offset,
                    with_payload=True,
                )
                results, offset = response if isinstance(response, tuple) else (response.points, None)

                for point in results:
                    p = point.payload or {}
                    if (p.get("chunk_index") or 0) != 0:
                        continue
                    post_id = p.get("post_id", "")
                    if not post_id:
                        continue

                    # entities may be stored as list[str] or list[dict] depending on version
                    entities_raw = p.get("entities") or []
                    entities = [
                        e if isinstance(e, dict) else {"name": e, "type": "concept"}
                        for e in entities_raw if e
                    ]

                    post = RedditPost(
                        id=post_id,
                        title=p.get("title", ""),
                        body=p.get("text", ""),
                        author=p.get("author", ""),
                        subreddit=p.get("subreddit", ""),
                        score=int(p.get("score") or 0),
                        timestamp=float(p.get("timestamp") or 0.0),
                        url=p.get("url", ""),
                        time_window=p.get("time_window", ""),
                        topics=p.get("topics") or [],
                        entities=entities,
                        sentiment=float(p.get("sentiment") or 0.0),
                    )
                    self.add_post(post)
                    added += 1

                if offset is None:
                    break

            print(f"[GraphDB] Rebuilt graph with {added} posts.", flush=True)

        except Exception as e:
            logger.warning("Graph rebuild from Qdrant failed: %s", e)
            print(f"[GraphDB] Rebuild failed ({e}) — graph will populate on next fetch.", flush=True)

    def _upsert_author(self, username: str, ts: float) -> None:
        try:
            self._conn.execute(
                "CREATE (:Author {username: $u, first_seen_ts: $ts, "
                "last_seen_ts: $ts, total_posts: 1})",
                {"u": username, "ts": ts},
            )
        except Exception:
            try:
                self._conn.execute(
                    "MATCH (a:Author {username: $u}) "
                    "SET a.last_seen_ts = $ts, a.total_posts = a.total_posts + 1",
                    {"u": username, "ts": ts},
                )
            except Exception as e:
                logger.debug("Author upsert error: %s", e)

    def _upsert_subreddit(self, name: str, ts: float) -> None:
        try:
            self._conn.execute(
                "CREATE (:Subreddit {name: $n, first_seen_ts: $ts, last_seen_ts: $ts})",
                {"n": name, "ts": ts},
            )
        except Exception:
            try:
                self._conn.execute(
                    "MATCH (s:Subreddit {name: $n}) SET s.last_seen_ts = $ts",
                    {"n": name, "ts": ts},
                )
            except Exception as e:
                logger.debug("Subreddit upsert error: %s", e)

    def _upsert_topic(self, name: str, ts: float) -> None:
        n = name.lower()
        try:
            self._conn.execute(
                "CREATE (:Topic {name: $n, first_seen_ts: $ts, "
                "last_seen_ts: $ts, mention_count: 1})",
                {"n": n, "ts": ts},
            )
        except Exception:
            try:
                self._conn.execute(
                    "MATCH (t:Topic {name: $n}) "
                    "SET t.last_seen_ts = $ts, t.mention_count = t.mention_count + 1",
                    {"n": n, "ts": ts},
                )
            except Exception as e:
                logger.debug("Topic upsert error: %s", e)

    def _upsert_entity(self, name: str, etype: str, ts: float) -> None:
        try:
            self._conn.execute(
                "CREATE (:Entity {name: $n, entity_type: $et, "
                "first_seen_ts: $ts, last_seen_ts: $ts})",
                {"n": name, "et": etype, "ts": ts},
            )
        except Exception:
            try:
                self._conn.execute(
                    "MATCH (e:Entity {name: $n}) SET e.last_seen_ts = $ts",
                    {"n": name, "ts": ts},
                )
            except Exception as e:
                logger.debug("Entity upsert error: %s", e)

    def add_post(self, post: RedditPost) -> None:
        ts = post.timestamp or 0.0

        try:
            self._conn.execute(
                """CREATE (:Post {id: $id, title: $title, body: $body,
                   author: $author, subreddit: $sub, score: $score,
                   timestamp: $ts, url: $url, time_window: $tw, sentiment: $sent})""",
                {
                    "id": post.id, "title": post.title[:500],
                    "body": post.body[:2000],
                    "author": post.author, "sub": post.subreddit,
                    "score": post.score, "ts": ts,
                    "url": post.url, "tw": post.time_window,
                    "sent": post.sentiment,
                },
            )
        except Exception as e:
            if "primary key" not in str(e).lower() and "already exist" not in str(e).lower():
                logger.debug("Post node error: %s", e)
            return  # already stored — skip edges to avoid duplicates

        if post.author and post.author != "[deleted]":
            self._upsert_author(post.author, ts)
            try:
                self._conn.execute(
                    "MATCH (a:Author {username: $u}), (p:Post {id: $pid}) "
                    "CREATE (a)-[:AUTHORED {timestamp: $ts}]->(p)",
                    {"u": post.author, "pid": post.id, "ts": ts},
                )
            except Exception:
                pass

        if post.subreddit:
            self._upsert_subreddit(post.subreddit, ts)
            try:
                self._conn.execute(
                    "MATCH (p:Post {id: $pid}), (s:Subreddit {name: $sn}) "
                    "CREATE (p)-[:IN_SUBREDDIT {timestamp: $ts}]->(s)",
                    {"pid": post.id, "sn": post.subreddit, "ts": ts},
                )
            except Exception:
                pass

        stored_topics: list[str] = []
        for topic in post.topics:
            if not topic:
                continue
            tname = topic.lower()
            self._upsert_topic(tname, ts)
            try:
                self._conn.execute(
                    "MATCH (p:Post {id: $pid}), (t:Topic {name: $tn}) "
                    "CREATE (p)-[:DISCUSSES {confidence: $c, sentiment: $s, timestamp: $ts}]->(t)",
                    {"pid": post.id, "tn": tname, "c": 0.9, "s": post.sentiment, "ts": ts},
                )
                stored_topics.append(tname)
            except Exception:
                pass

        # Draw CO_OCCURS edges for every topic pair in this post (bidirectional).
        for i, t1 in enumerate(stored_topics):
            for t2 in stored_topics[i + 1:]:
                for src, dst in [(t1, t2), (t2, t1)]:
                    try:
                        self._conn.execute(
                            "MATCH (a:Topic {name: $s}), (b:Topic {name: $d}) "
                            "CREATE (a)-[:CO_OCCURS {timestamp: $ts}]->(b)",
                            {"s": src, "d": dst, "ts": ts},
                        )
                    except Exception:
                        pass

        for ent in post.entities:
            name = ent.get("name", "") if isinstance(ent, dict) else str(ent)
            etype = ent.get("type", "concept") if isinstance(ent, dict) else "concept"
            if not name:
                continue
            self._upsert_entity(name, etype, ts)
            try:
                self._conn.execute(
                    "MATCH (p:Post {id: $pid}), (e:Entity {name: $en}) "
                    "CREATE (p)-[:MENTIONS {timestamp: $ts, sentiment: $s}]->(e)",
                    {"pid": post.id, "en": name, "ts": ts, "s": post.sentiment},
                )
            except Exception:
                pass

    def search_by_topic(
        self,
        topics: list[str],
        start_ts: float | None = None,
        end_ts: float | None = None,
        top_k: int = 15,
    ) -> list[RetrievalResult]:
        """Four search strategies per topic: direct topic match, entity match, title text, CO_OCCURS 2-hop."""
        results: list[RetrievalResult] = []
        seen: set[str] = set()

        def _collect(node, label: str) -> None:
            pid = self._node_val(node, "id")
            if pid and pid not in seen:
                seen.add(pid)
                results.append(self._node_to_result(node, label))

        for topic in topics:
            tl = topic.lower()

            # Strategy 1: topic name CONTAINS search term (bidirectional)
            try:
                q = ("MATCH (p:Post)-[:DISCUSSES]->(t:Topic) "
                     "WHERE t.name CONTAINS $tl OR $tl CONTAINS t.name ")
                params: dict[str, Any] = {"tl": tl}
                if start_ts is not None:
                    q += " AND p.timestamp >= $start"; params["start"] = start_ts
                if end_ts is not None:
                    q += " AND p.timestamp <= $end"; params["end"] = end_ts
                q += " RETURN p ORDER BY p.score DESC LIMIT $lim"
                params["lim"] = top_k
                res = self._conn.execute(q, params)
                while res.has_next():
                    _collect(res.get_next()[0], topic)
            except Exception as e:
                logger.debug("strategy1 error (%s): %s", topic, e)

            # Strategy 2: entity name CONTAINS (catches "OpenAI", "GPT-4", etc.)
            try:
                q = ("MATCH (p:Post)-[:MENTIONS]->(e:Entity) "
                     "WHERE e.name CONTAINS $tl OR $tl CONTAINS e.name ")
                params = {"tl": tl}
                if start_ts is not None:
                    q += " AND p.timestamp >= $start"; params["start"] = start_ts
                if end_ts is not None:
                    q += " AND p.timestamp <= $end"; params["end"] = end_ts
                q += " RETURN p ORDER BY p.score DESC LIMIT $lim"
                params["lim"] = top_k
                res = self._conn.execute(q, params)
                while res.has_next():
                    _collect(res.get_next()[0], topic)
            except Exception as e:
                logger.debug("strategy2 error (%s): %s", topic, e)

            # Strategy 3: post title text search (useful for short terms like "llm")
            if len(tl) >= 3:
                try:
                    q = "MATCH (p:Post) WHERE lower(p.title) CONTAINS $tl "
                    params = {"tl": tl}
                    if start_ts is not None:
                        q += " AND p.timestamp >= $start"; params["start"] = start_ts
                    if end_ts is not None:
                        q += " AND p.timestamp <= $end"; params["end"] = end_ts
                    q += " RETURN p ORDER BY p.score DESC LIMIT $lim"
                    params["lim"] = top_k
                    res = self._conn.execute(q, params)
                    while res.has_next():
                        _collect(res.get_next()[0], topic)
                except Exception as e:
                    logger.debug("strategy3 error (%s): %s", topic, e)

            # Strategy 4: CO_OCCURS 2-hop — finds posts about topics related to the search term
            try:
                q = (
                    "MATCH (t1:Topic)-[:CO_OCCURS]->(t2:Topic)<-[:DISCUSSES]-(p:Post) "
                    "WHERE t1.name CONTAINS $tl OR $tl CONTAINS t1.name "
                )
                params = {"tl": tl}
                if start_ts is not None:
                    q += " AND p.timestamp >= $start"; params["start"] = start_ts
                if end_ts is not None:
                    q += " AND p.timestamp <= $end"; params["end"] = end_ts
                q += " RETURN p ORDER BY p.score DESC LIMIT $lim"
                params["lim"] = top_k // 2
                res = self._conn.execute(q, params)
                while res.has_next():
                    _collect(res.get_next()[0], f"{topic}[co_occurs]")
            except Exception as e:
                logger.debug("strategy4 co_occurs error (%s): %s", topic, e)

        return results[:top_k]

    def get_related_topics(self, topics: list[str], top_k: int = 10) -> list[dict]:
        """CO_OCCURS traversal — returns topics that most often appear alongside the given ones."""
        counts: dict[str, int] = {}
        for topic in topics[:3]:
            tl = topic.lower()
            try:
                q = (
                    "MATCH (t1:Topic)-[:CO_OCCURS]->(t2:Topic) "
                    "WHERE (t1.name CONTAINS $tl OR $tl CONTAINS t1.name) "
                    "  AND t2.name <> $tl "
                    "RETURN t2.name, count(*) as cnt ORDER BY cnt DESC LIMIT $lim"
                )
                res = self._conn.execute(q, {"tl": tl, "lim": top_k})
                while res.has_next():
                    row = res.get_next()
                    if row[0]:
                        counts[row[0]] = counts.get(row[0], 0) + (row[1] or 0)
            except Exception as e:
                logger.debug("get_related_topics error: %s", e)
        return [
            {"topic": k, "co_count": v}
            for k, v in sorted(counts.items(), key=lambda x: -x[1])[:top_k]
        ]

    def get_temporal_summary(self, topics: list[str], start_ts: float, end_ts: float) -> dict:
        topic_filter = " OR ".join(f"t.name CONTAINS '{t.lower()}'" for t in topics[:3])
        try:
            q = f"""
                MATCH (p:Post)-[:DISCUSSES]->(t:Topic)
                WHERE ({topic_filter})
                  AND p.timestamp >= $start AND p.timestamp <= $end
                RETURN
                  count(DISTINCT p) as post_count,
                  avg(p.score) as avg_score,
                  avg(p.sentiment) as avg_sentiment
            """
            res = self._conn.execute(q, {"start": start_ts, "end": end_ts})
            if res.has_next():
                row = res.get_next()
                return {
                    "post_count": row[0] or 0,
                    "avg_score": round(row[1] or 0, 1),
                    "avg_sentiment": round(row[2] or 0, 3),
                }
        except Exception as e:
            logger.debug("Temporal summary error: %s", e)
        return {"post_count": 0, "avg_score": 0, "avg_sentiment": 0}

    def get_top_authors(
        self,
        topics: list[str],
        start_ts: float | None = None,
        end_ts: float | None = None,
        limit: int = 10,
    ) -> list[dict]:
        """3-hop traversal: Author → Post → Topic. Returns most active authors on a topic."""
        topic_filter = " OR ".join(f"t.name CONTAINS '{t.lower()}'" for t in topics[:3])
        try:
            q = f"""
                MATCH (a:Author)-[:AUTHORED]->(p:Post)-[:DISCUSSES]->(t:Topic)
                WHERE ({topic_filter})
            """
            params: dict = {}
            if start_ts:
                q += " AND p.timestamp >= $start"; params["start"] = start_ts
            if end_ts:
                q += " AND p.timestamp <= $end"; params["end"] = end_ts
            q += f"""
                RETURN a.username, count(DISTINCT p) as cnt,
                       avg(p.score) as avg_score, avg(p.sentiment) as avg_sentiment
                ORDER BY cnt DESC LIMIT {limit}
            """
            res = self._conn.execute(q, params)
            rows = []
            while res.has_next():
                row = res.get_next()
                rows.append({
                    "author": row[0], "post_count": row[1],
                    "avg_score": round(row[2] or 0, 1),
                    "avg_sentiment": round(row[3] or 0, 3),
                })
            return rows
        except Exception as e:
            logger.debug("Top authors traversal error: %s", e)
            return []

    def count_posts(self) -> int:
        try:
            res = self._conn.execute("MATCH (p:Post) RETURN count(p)")
            row = res.get_next()
            return row[0] if row else 0
        except Exception:
            return 0

    def get_existing_post_ids(self) -> set[str]:
        ids: set[str] = set()
        try:
            res = self._conn.execute("MATCH (p:Post) RETURN p.id")
            while res.has_next():
                row = res.get_next()
                if row[0]:
                    ids.add(row[0])
        except Exception:
            pass
        return ids

    @staticmethod
    def _node_val(node, field: str):
        try:
            if isinstance(node, dict):
                return node.get(field)
            return getattr(node, field, None)
        except Exception:
            return None

    def _node_to_result(self, node, matched_topic: str) -> RetrievalResult:
        def gv(f, default=None):
            return self._node_val(node, f) or default
        ts = gv("timestamp", 0.0) or 0.0
        return RetrievalResult(
            chunk_id=f"graph_{gv('id', '')}",
            text=f"{gv('title', '')} {gv('body', '')}"[:800],
            post_id=gv("id", ""),
            title=gv("title", ""),
            author=gv("author", ""),
            subreddit=gv("subreddit", ""),
            timestamp=float(ts),
            score=int(gv("score", 0) or 0),
            url=gv("url", ""),
            time_window=gv("time_window", ""),
            topics=[matched_topic],
            sentiment=float(gv("sentiment", 0.0) or 0.0),
            relevance_score=0.5,
            source="graph",
        )
