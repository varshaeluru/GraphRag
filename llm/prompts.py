"""LLM prompt templates."""


QUERY_ANALYSIS_PROMPT = """Analyze this user question about Reddit discussions and extract structured metadata.

User query: "{query}"

Extract:
1. intent — one of: trend_analysis | comparison | opinion_mining | entity_search | factual_lookup
   - trend_analysis: how something evolved/changed over time
   - comparison: comparing two different periods, communities, or viewpoints
   - opinion_mining: what people think/feel about something
   - entity_search: who are the key people/orgs/projects involved
   - factual_lookup: specific factual question

2. topics — 2-5 specific keywords that best represent the subject (lowercase, no stopwords)

3. entities — specific named things mentioned (people, organizations, AI models, projects)

4. time_expression — the time period referenced as a string exactly as phrased, or null
   Examples: "last 6 months", "Q1 2025", "past year", "last month"

5. compare_periods — if query compares TWO time periods, list both expressions; else null

6. subreddits — specific subreddit names mentioned (without r/ prefix), or []

Return JSON object:
{{
  "intent": "trend_analysis",
  "topics": ["RAG", "retrieval augmented generation", "vector database"],
  "entities": ["LangChain", "LlamaIndex"],
  "time_expression": "last 6 months",
  "compare_periods": null,
  "subreddits": []
}}"""


ENTITY_EXTRACTION_PROMPT = """Extract structured metadata from these Reddit posts. Focus on AI, technology, science, or the topic domain present.

Posts (JSON array):
{posts_json}

For EACH post extract:
- topics: 2-5 specific topic keywords (lowercase, meaningful, avoid generic words like "post" or "reddit")
- entities: named entities with types — people (person), organizations (org), AI models/tools (technology), concepts (concept)
- sentiment: float from -1.0 (very negative) to 1.0 (very positive)

Return a JSON array (same order as input):
[
  {{
    "post_id": "abc123",
    "topics": ["large language models", "fine-tuning", "LoRA"],
    "entities": [
      {{"name": "GPT-4", "type": "technology"}},
      {{"name": "OpenAI", "type": "org"}}
    ],
    "sentiment": 0.4
  }}
]"""


COVERAGE_CHECK_PROMPT = """Given these retrieved Reddit post snippets and a user query, assess whether the existing data is sufficient to answer it well.

User query: "{query}"
Topics needed: {topics}
Time range needed: {time_range}

Retrieved snippets ({count} results):
{snippets}

Rate the coverage from 0.0 to 1.0:
- 0.0: No relevant data at all
- 0.3: Some tangentially related data but insufficient
- 0.6: Decent coverage but gaps exist
- 1.0: Comprehensive coverage

Return JSON: {{"coverage_score": 0.7, "reason": "brief explanation"}}"""


ANSWER_PROMPT = """You are an expert analyst synthesizing Reddit community discussions into a clear, cohesive answer.

User question: {query}
Intent: {intent} | Time range: {time_range} | Topics: {topics}

Reddit data (ranked by relevance):
{context}

CRITICAL RULES — follow these exactly:
1. Write a UNIFIED narrative answer, NOT a post-by-post summary. Never write "This post says...", "Post [N] discusses...", or walk through sources sequentially.
2. Organize by THEMES or PHASES, not by individual sources. Draw insights across multiple posts and present them as your own analysis.
3. NEVER quote or mention numerical scores, vote counts, subreddit scores, or sentiment values from the metadata — use the post content only.
4. When citing a specific claim, append a brief inline citation at the END of the sentence. Omit date if not available.
   ❌ WRONG: "In [r/india | u/avidstoner], a post mentions two brothers were arrested..."
   ✅ RIGHT:  "Two brothers from Rajasthan were arrested in connection with the leak [r/india | u/avidstoner | 2025-06-10]."
   Never start a sentence with "In [source]..." or "According to [source]...".
5. For trend_analysis: 3-4 tight paragraphs. Describe phases of how the topic evolved (e.g. "Early in the period...", "By mid-2025..."). End with a "Key Insights" section (3-5 bullets).
6. For comparison: structured side-by-side contrast by theme. End with Key Insights.
7. For opinion_mining / factual_lookup: synthesize the dominant views and notable outliers. End with Key Insights.
8. Always produce a complete, confident answer from the available data.

Write the answer now."""


COMPARISON_PROMPT = """Compare Reddit discussions about "{topic}" across two time periods.

Period 1 ({period1_label}) data:
{period1_context}

Period 2 ({period2_label}) data:
{period2_context}

RULES:
- Use the actual dates in each post header, not the period labels, to anchor your claims.
- If the data available doesn't perfectly match the requested periods, note the actual date range of posts you have and proceed with what's there — do not refuse or hedge excessively.
- Never generate numerical sentiment scores. Describe tone as "positive", "cautious", "critical", etc.
- Inline citations go at the end of sentences: "... [r/subreddit | u/author | date]."

Provide a structured analysis covering:
1. **Main Themes**: What were the dominant topics in each period?
2. **Tone Shift**: How did the overall tone/opinion evolve between the two periods?
3. **Emerging Ideas**: What new concerns or themes appeared in the later period?
4. **Community Activity**: Which subreddits or communities were most active in each period?
5. **Key Takeaway**: One paragraph synthesising the most important shift between the two periods.

Cite using [r/subreddit | u/author | date] format."""


SUBREDDIT_DISCOVERY_PROMPT = """Given a user query about Reddit discussions, suggest the most relevant subreddits to search.

User query: "{query}"
Topics: {topics}

List 3-5 subreddit names (without r/ prefix) most likely to have relevant discussions.
Consider both large general subreddits and specific niche ones.

Return JSON: {{"subreddits": ["MachineLearning", "artificial", "LocalLLaMA"]}}"""
