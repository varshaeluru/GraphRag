# GraphRAG Reddit Intelligence

A hybrid knowledge graph + vector search system that answers natural language questions about Reddit discussions. Ask anything — it fetches relevant posts on demand, builds a graph of who's talking about what, and synthesises a cited analyst-style answer.

No Reddit API key needed. No pre-seeding. Just ask.

---

## What it does

Type a question. The system figures out whether it already has enough data to answer, fetches from Reddit only if it doesn't, extracts entities and topics from the posts, stores them in both a vector database and a knowledge graph, runs a hybrid search across both, and hands a ranked set of evidence to an LLM to synthesise into a cohesive answer.

The knowledge base grows with every question you ask. Ask about Indian cricket, then NEET paper leaks, then LLM sentiment — each query leaves the data it fetched available for follow-up questions instantly.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│  QueryAgent                                                     │
│  • classifies intent (trend / comparison / factual / ...)       │
│  • extracts topics, entities, time range, subreddit hints       │
└────────────────────────────┬────────────────────────────────────┘
                             │ QueryAnalysis
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  Coverage Check  (QdrantStore.check_coverage)                   │
│  • embeds each topic → cosine search at threshold 0.55          │
│  • if coverage < 0.25 → trigger fetch                           │
│  • for trend queries: checks time-agnostic coverage only        │
└────────────────────────────┬────────────────────────────────────┘
                             │ needs data?
                   ┌─────────┴──────────┐
                   │ YES                │ NO
                   ▼                   │
     ┌─────────────────────────┐       │
     │  DataAgent              │       │
     │  • scrapes old.reddit.com│       │
     │  • 3 time windows for   │       │
     │    trend/comparison     │       │
     └───────────┬─────────────┘       │
                 │ posts + comments    │
                 ▼                     │
     ┌─────────────────────────┐       │
     │  IngestionAgent         │       │
     │  1. LLM entity extract  │       │
     │  2. chunk (400c / 60ov) │       │
     │  3. embed (Gemini 3072d)│       │
     │  4. upsert Qdrant       │       │
     │  5. upsert Kuzu graph   │       │
     └───────────┬─────────────┘       │
                 └──────────┬──────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  HybridRetriever                                                │
│                                                                 │
│  ┌──────────────────────┐    ┌──────────────────────────────┐  │
│  │  Qdrant Vector Search │    │  Kuzu Graph Traversal        │  │
│  │  • embed query        │    │  • 4 strategies:             │  │
│  │  • cosine @ 0.50      │    │    - Topic CONTAINS          │  │
│  │  • time/sub filters   │    │    - Entity CONTAINS         │  │
│  │  • top 15             │    │    - Title text search       │  │
│  └──────────┬───────────┘    │    - CO_OCCURS 2-hop         │  │
│             │                │  • CO_OCCURS expansion first  │  │
│             │                └──────────┬───────────────────┘  │
│             └──────────┬───────────────┘                       │
│                        │                                       │
│                        ▼                                       │
│            Reciprocal Rank Fusion (k=60)                       │
│            posts in both lists get score boost                  │
└────────────────────────┬────────────────────────────────────────┘
                         │ top-k RetrievalResults
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  AnswerAgent                                                    │
│  • builds context string (capped at 8000 chars)                 │
│  • Groq (llama-3.3-70b) primary, Gemini 2.5 Flash fallback     │
│  • synthesises themed narrative with inline citations           │
└─────────────────────────────────────────────────────────────────┘
```

### Knowledge Graph Schema (v3_temporal)

The graph stores **who** said **what** about **which topics** and **when** — enabling traversals that pure vector search cannot do.

```
(Author) ──AUTHORED──► (Post) ──IN_SUBREDDIT──► (Subreddit)
                         │
                ┌────────┴────────┐
           DISCUSSES           MENTIONS
                │                  │
            (Topic)            (Entity)
               │
           CO_OCCURS
               │
            (Topic)   ← same-post topic co-occurrence
```

Every node carries `first_seen_ts` and `last_seen_ts`. Every edge carries a `timestamp`. This enables queries like "which topics appeared together most in Q1 2025?" through actual graph traversal rather than approximate vector similarity.

The CO_OCCURS edges are what make the graph genuinely useful. When two topics appear in the same post, an edge is drawn between them. At retrieval time, the retriever expands the search terms by finding topics that frequently co-occur with the query terms — so asking about "deepseek" automatically also retrieves posts about "reasoning models" and "benchmarks" if they co-occur in the stored data.

---

## Why this architecture

**Why a knowledge graph alongside vectors?**

Vector search is excellent at "find me something semantically similar to this query." It falls apart for structural questions: who are the most active voices on this topic, which topics always appear together, how did discussion shift from one subreddit to another over time? Those questions need relationship traversal, not similarity scoring. The hybrid approach gets both — vectors find semantically close documents, the graph finds structurally related ones, and RRF merges the two ranked lists.

**Why RRF instead of weighted score fusion?**

Weighted fusion requires tuning: you have to decide how much weight to give the vector score vs the graph score, and those scores live on completely different scales. RRF uses only rank position, which is scale-invariant. The single parameter k=60 is robust to a wide range of values and doesn't need per-dataset tuning. In practice it consistently outperforms weighted combinations.

**Why scrape old.reddit.com instead of using the Reddit API?**

Reddit significantly restricted its API free tier in 2023. old.reddit.com returns fully server-rendered HTML with the same `data-*` attributes as the API responses (post IDs, timestamps, scores, authors). No credentials, no rate-limit approval, no monthly token budget. The scraper handles 429s with adaptive backoff (30s → 60s → 120s) and resets throttle state on successful responses.

**Why on-demand fetching instead of pre-seeding?**

Pre-seeding requires knowing the topics in advance and running a slow scraping job before the first use. On-demand fetching means the knowledge base grows around what users actually ask. The first question on a new topic takes 30–90 seconds. Every follow-up answers instantly from local storage. The coverage check (cosine similarity against stored embeddings) acts as the cache-hit/miss gate.

**Why Groq primary + Gemini fallback?**

Groq's llama-3.3-70b is fast and the free tier gives 500K daily tokens — more than enough for typical development use. The actual bottleneck is Gemini embeddings (100 req/min on free tier), not generation. The `generate()` function in `llm/client.py` catches rate-limit errors and falls back to Gemini 2.5 Flash automatically, so the system stays available under heavy use.

---

## Tech stack

| Component | Library | Why |
|-----------|---------|-----|
| Vector DB | `qdrant-client` (local file mode) | No server process. Cosine distance, payload filtering by timestamp/subreddit, and bulk scroll for dedup checks. Persists to `./data/qdrant_db/`. |
| Graph DB | `kuzu` ≥ 0.11 (single-file mode) | Embedded, no server. Cypher-like query language. The single-file model makes schema migrations clean — delete the file, rebuild from Qdrant payloads. |
| Embeddings | `google-genai` — `gemini-embedding-2` | 3072-dimensional vectors. Best retrieval quality available on the Gemini free tier. Used for both document storage and query-time embedding. |
| LLM (primary) | `groq` — `llama-3.3-70b-versatile` | Fast, accurate, 128K context window, generous free tier. |
| LLM (fallback) | `google-genai` — `gemini-2.5-flash` | Auto-triggered on Groq rate-limit or error. |
| Web scraping | `beautifulsoup4` + stdlib `urllib` | No extra HTTP library. Handles gzip, 429 backoff, and Reddit's two distinct page layouts (listing vs search results). |
| Reddit API (optional) | `praw` | Used when `REDDIT_CLIENT_ID` and `REDDIT_CLIENT_SECRET` are set in `.env`. Falls back to HTML scraper otherwise. |
| Data models | `pydantic` v2 | Typed models (`RedditPost`, `Chunk`, `QueryAnalysis`, `RetrievalResult`, `Answer`) shared across every layer. |
| UI | `streamlit` | A functional chat interface in minimal code. Citations are highlighted with blue spans via `unsafe_allow_html`. |
| Package manager | `uv` | Substantially faster than pip for dependency resolution and installation. |

---

## Setup

**Prerequisites:** Python ≥ 3.12, `uv` installed.

Install uv if you don't have it:
```bash
pip install uv
```

You need two free API keys:
- **Gemini**: [aistudio.google.com](https://aistudio.google.com) → Get API key (used for embeddings + LLM fallback)
- **Groq**: [console.groq.com](https://console.groq.com) → Create API Key (used for answer generation)

### Step 1 — Clone and install

```bash
git clone <your-repo-url>
cd AI_Assignment
uv sync
```

### Step 2 — Configure

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_key_here
GEMINI_API_KEY=your_gemini_key_here

# Optional: Reddit API credentials for PRAW scraper (better performance)
# Without these, the HTML scraper runs automatically.
# REDDIT_CLIENT_ID=your_client_id
# REDDIT_CLIENT_SECRET=your_client_secret
# REDDIT_USERNAME=your_username
```

### Step 3 — Run

```bash
uv run streamlit run main.py
```

Opens at `http://localhost:8501`. Ask your first question — the system will scrape Reddit, ingest the data, and return an answer. All subsequent questions on the same topic skip the scrape entirely.

### Resetting the knowledge base

```bash
rm -rf ./data
```

The app recreates everything on the next startup.

---

## Project structure

```
├── main.py                    # Streamlit UI + citation highlighter
├── config.py                  # All constants, time window configs, helpers
├── agents/
│   ├── orchestrator.py        # Top-level pipeline: query → coverage → fetch → retrieve → answer
│   ├── query_agent.py         # Intent classification, topic/entity/time extraction
│   ├── data_agent.py          # Decides when and where to scrape
│   ├── ingestion_agent.py     # Extract → chunk → embed → store pipeline
│   └── answer_agent.py        # Builds context, calls LLM, returns Answer
├── retrieval/
│   └── hybrid.py              # Vector + graph + RRF fusion
├── storage/
│   ├── qdrant_store.py        # Qdrant wrapper (upsert, search, coverage check)
│   ├── graph_store.py         # Kuzu wrapper (v3_temporal schema, 4-strategy search)
│   └── models.py              # Pydantic models shared across all layers
├── data/
│   ├── reddit_scraper.py      # old.reddit.com HTML scraper (no credentials)
│   ├── praw_scraper.py        # PRAW scraper (used when API creds are set)
│   └── chunker.py             # Character-level chunking with metadata inheritance
└── llm/
    ├── client.py              # generate() and embed_texts() with Groq/Gemini fallback
    └── prompts.py             # All prompt templates
```

---

## Example questions

**Trend analysis** — how something evolved:
> "How has sentiment around large language models changed in the last 6 months?"
> "What emerging AI topics gained traction in early 2025?"

**Comparison** — two periods or perspectives:
> "Compare discussions about open-source vs closed-source AI in Q1 vs Q2 2025"
> "How did the conversation around NEET change before and after the paper leak?"

**Opinion mining** — what people actually think:
> "What are people's main concerns about AI safety on Reddit?"
> "How does Reddit feel about E20 fuel adoption in India?"

**Entity search** — who is involved:
> "Who are the most influential voices in open-source AI discussions?"
> "Which authors are most active on Indian education policy topics?"

**Factual lookup** — specific events:
> "What actions were taken against the NEET paper leak accused?"
> "What happened with the Nvidia RTX Spark announcement?"

---

## Data pipeline in detail

When you ask a question for the first time on a topic:

1. **Query analysis** — one LLM call extracts intent, topics, entities, time range, and suggested subreddits. Falls back to keyword extraction if the LLM call fails.

2. **Coverage check** — each extracted topic is embedded and searched in Qdrant at cosine threshold 0.55. If fewer than 25% of possible hits are found, a fetch is triggered. For trend queries, the check is deliberately time-agnostic: it only asks "do we have *any* posts on this topic", not "do we have posts from the exact requested window" — that distinction prevents redundant re-scrapes on every follow-up question.

3. **Reddit scrape** — trend and comparison queries scrape three time windows (month, year, all-time) to get temporal spread. Other queries scrape a single window matched to the requested range. The HTML scraper reads `data-timestamp` attributes from listing pages and falls back to detail page parsing for accuracy.

4. **Ingestion** — posts are deduplicated against already-stored IDs, then processed in batches of 8 through an LLM call for entity, topic, and sentiment extraction. Each post is chunked into 400-character segments with 60-character overlap. Every chunk inherits its parent post's metadata (author, subreddit, timestamp, topics, sentiment) so retrieval results carry complete provenance.

5. **Hybrid retrieval** — the query is embedded and searched in Qdrant (vector path, top 15). Simultaneously, the graph is searched using topic and entity keywords with CO_OCCURS expansion (graph path, top 15). RRF merges both ranked lists, giving a relevance boost to posts that appeared in both.

6. **Answer synthesis** — the top results (capped at 8,000 characters of context) are passed to the LLM with explicit instructions: synthesise by theme, not by source; place citations at the end of sentences; produce 3–4 paragraphs plus a Key Insights section. The response is rendered in the UI with Reddit citations highlighted in blue.

---

## Known limitations

- **First-query latency** — scraping + embedding 15 posts with comments takes 30–90 seconds on a new topic. This is a one-time cost per topic.

- **Gemini embedding rate limit** — the free tier caps at 100 requests/minute. The ingestion pipeline paces automatically at ~0.65s per request. Large batches (50+ posts) can take 2–3 minutes to embed.

- **Graph traversal on cold starts** — Kuzu graph traversal returns nothing until data is ingested. On the very first query for any topic, all results come from the vector path. The graph enriches retrieval on follow-up queries once relationships are built.

- **Timestamp accuracy** — Reddit's search result pages sometimes don't include timestamps in the listing HTML. The scraper fetches each post's detail page to get the real timestamp. If that also fails, the post is stored with today's date, which can skew time-range filtering.

---

## Assignment compliance

| Requirement | Implementation |
|-------------|----------------|
| Entity-relationship model | 5 node types (Author, Post, Subreddit, Topic, Entity), 5 relationship types (AUTHORED, IN\_SUBREDDIT, DISCUSSES, MENTIONS, CO\_OCCURS) |
| Temporal attributes | `first_seen_ts`, `last_seen_ts` on all nodes; `timestamp` on all edges |
| Multiple time windows | 3 windows (month / year / all-time) used in trend and comparison fetches |
| Knowledge graph traversal | 4-strategy search in GraphStore + CO\_OCCURS 2-hop expansion at retrieval time |
| Hybrid retrieval | RRF fusion of vector (Qdrant cosine) + graph (Kuzu traversal) |
| Multi-hop graph queries | `Author → AUTHORED → Post → DISCUSSES → Topic → CO_OCCURS → Topic` (3+ hops) |
| Sentiment analysis | LLM-extracted per post during ingestion, stored on DISCUSSES and MENTIONS edges |
| Live data ingestion | On-demand scraping with post-ID deduplication, triggered by coverage check |
