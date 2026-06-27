"""Pydantic data models shared across all layers."""

from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field


class RedditPost(BaseModel):
    id: str
    title: str
    body: str
    author: str
    subreddit: str
    score: int
    timestamp: float          # Unix UTC from created_utc
    url: str
    time_window: str          # e.g. "Q2_2025"
    topics: list[str] = Field(default_factory=list)
    entities: list[dict] = Field(default_factory=list)   # [{"name": ..., "type": ...}]
    sentiment: float = 0.0


class Comment(BaseModel):
    id: str
    body: str
    author: str
    post_id: str
    score: int
    timestamp: float
    subreddit: str


class Chunk(BaseModel):
    chunk_id: str
    text: str
    post_id: str
    title: str
    author: str
    subreddit: str
    timestamp: float
    score: int
    url: str
    time_window: str
    chunk_index: int
    total_chunks: int
    content_type: str          # "post" | "comment"
    topics: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)    # flat names for filtering
    sentiment: float = 0.0


class QueryAnalysis(BaseModel):
    original_query: str
    intent: str                # trend_analysis | comparison | opinion_mining | entity_search | factual_lookup
    topics: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    time_expression: Optional[str] = None
    start_ts: Optional[float] = None    # Unix timestamp
    end_ts: Optional[float] = None
    compare_periods: Optional[list[str]] = None   # ["last month", "last year"]
    subreddits: list[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    chunk_id: str
    text: str
    post_id: str
    title: str
    author: str
    subreddit: str
    timestamp: float
    score: int
    url: str
    time_window: str
    topics: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    sentiment: float = 0.0
    relevance_score: float = 0.0
    source: str = "vector"    # "vector" | "graph" | "both"


class Answer(BaseModel):
    text: str
    sources: list[RetrievalResult] = Field(default_factory=list)
    query_analysis: Optional[QueryAnalysis] = None
    fetched_new_data: bool = False
    new_posts_count: int = 0
    error: Optional[str] = None
