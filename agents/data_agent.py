"""Decides what to scrape and when, then hands raw posts/comments to the ingestion pipeline."""

from __future__ import annotations

import logging

import config
from storage.models import RedditPost, Comment, QueryAnalysis
from data.reddit_scraper import get_scraper

logger = logging.getLogger(__name__)


class DataAgent:
    def __init__(self) -> None:
        self._scraper = get_scraper()

    def fetch_for_query(
        self,
        analysis: QueryAnalysis,
        subreddits: list[str] | None = None,
    ) -> tuple[list[RedditPost], list[Comment]]:
        target_subs = subreddits or analysis.subreddits or ["all"]

        if analysis.intent == "trend_analysis":
            return self._fetch_trend_data(analysis, target_subs)

        # Comparison needs historical reach — one broad "all-time" fetch beats
        # 3 narrow windows since we filter by timestamp at retrieval, not at scrape time.
        if analysis.intent == "comparison":
            return self._fetch_comparison_data(analysis, target_subs)

        topics = analysis.topics + analysis.entities
        if not topics:
            topics = [analysis.original_query]

        time_filter = self._time_filter_for_range(analysis.start_ts, analysis.end_ts)
        logger.info(
            "DataAgent: fetching topics=%s, time_filter=%s, subs=%s",
            topics[:3], time_filter, target_subs,
        )

        posts, comments = self._scraper.scrape_for_query(
            topics=topics,
            subreddits=target_subs,
            time_filter=time_filter,
            posts_per_query=10,
        )
        return posts, comments

    def _fetch_comparison_data(
        self,
        analysis: QueryAnalysis,
        target_subs: list[str],
    ) -> tuple[list[RedditPost], list[Comment]]:
        stop_words = {"how", "has", "have", "been", "what", "when", "are", "the",
                      "that", "this", "with", "from", "will", "does", "did", "can",
                      "changed", "change", "over", "last", "past", "recent", "compare",
                      "versus", "vs", "between", "discussion", "discussions"}
        good_topics = [t for t in (analysis.topics + analysis.entities)
                       if len(t) >= 3 and t.lower() not in stop_words]
        search_q = " ".join(good_topics[:4]) if good_topics else analysis.original_query

        sub = target_subs[0] if target_subs else "all"
        logger.info("DataAgent comparison fetch: q='%s' sub=%s time_filter=all limit=25", search_q[:60], sub)

        # Single broad fetch with time_filter="all" — Reddit returns top posts ever,
        # which maximises the chance of spanning both requested comparison periods.
        posts, cmts = self._scraper.search_posts(
            query=search_q,
            subreddit=sub,
            time_filter="all",
            limit=25,
        )
        all_posts: list[RedditPost] = []
        all_comments: list[Comment] = []
        seen: set[str] = set()
        for p in posts:
            if p.id not in seen:
                seen.add(p.id)
                all_posts.append(p)
                all_comments.extend([c for c in cmts if c.post_id == p.id])
        logger.info("Comparison fetch done: %d posts, %d comments", len(all_posts), len(all_comments))
        return all_posts, all_comments

    def _fetch_trend_data(
        self,
        analysis: QueryAnalysis,
        target_subs: list[str],
    ) -> tuple[list[RedditPost], list[Comment]]:
        """Scrapes 3 time windows (month/year/all) to get temporal spread for trend queries."""
        all_posts: list[RedditPost] = []
        all_comments: list[Comment] = []
        seen: set[str] = set()

        sub = target_subs[0] if target_subs else "all"

        # Use short topic keywords rather than the full question — Reddit returns better
        # results for "LLM sentiment" than for the entire verbose question string.
        stop_words = {"how", "has", "have", "been", "what", "when", "are", "the",
                      "that", "this", "with", "from", "will", "does", "did", "can",
                      "changed", "change", "over", "last", "past", "recent", "months",
                      "weeks", "years", "around", "about", "into", "some", "many"}
        good_topics = [t for t in (analysis.topics + analysis.entities) if len(t) >= 3 and t not in stop_words]
        if good_topics:
            search_q = " ".join(good_topics[:4])
        else:
            words = [w.lower() for w in analysis.original_query.split()
                     if len(w) >= 4 and w.lower() not in stop_words]
            search_q = " ".join(words[:5]) or analysis.original_query

        logger.info("DataAgent trend fetch: q='%s' across 3 time windows", search_q[:60])

        for win in config.TIME_WINDOW_CONFIGS:
            posts, cmts = self._scraper.search_posts(
                query=search_q,
                subreddit=sub,
                time_filter=win["praw_filter"],
                limit=5,
            )
            for p in posts:
                if p.id not in seen:
                    seen.add(p.id)
                    all_posts.append(p)
                    all_comments.extend([c for c in cmts if c.post_id == p.id])

        logger.info("Trend fetch done: %d posts, %d comments", len(all_posts), len(all_comments))
        return all_posts, all_comments

    @staticmethod
    def _time_filter_for_range(start_ts: float | None, end_ts: float | None) -> str:
        if start_ts is None:
            return "year"
        from datetime import datetime, timedelta
        span_days = (datetime.now().timestamp() - start_ts) / 86400
        if span_days <= 7:
            return "week"
        if span_days <= 30:
            return "month"
        if span_days <= 365:
            return "year"
        return "all"
