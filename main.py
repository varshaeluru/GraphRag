from __future__ import annotations

import logging
import os
import re

from dotenv import load_dotenv
import streamlit as st

load_dotenv(override=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

st.set_page_config(
    page_title="GraphRAG Reddit Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

_GROQ_KEY = os.getenv("GROQ_API_KEY", "")
_GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
if not _GROQ_KEY and not _GEMINI_KEY:
    st.error(
        "**No LLM API keys set.** Add at least one to your `.env` file:\n\n"
        "```\nGROQ_API_KEY=your_groq_key_here\n"
        "GEMINI_API_KEY=your_gemini_key_here\n```"
    )
    st.stop()
if not _GEMINI_KEY:
    st.warning("**GEMINI_API_KEY missing** — embeddings will fail.", icon="⚠️")


@st.cache_resource(show_spinner="⏳ Starting up...")
def get_orchestrator():
    from agents.orchestrator import Orchestrator
    return Orchestrator()


# Wraps [r/subreddit | u/Author | date] citations in a blue tag so they stand
# out visually without cluttering the answer text.
_CITATION_RE = re.compile(r'\[r/[^\]]+\]')

def _render_answer(text: str) -> None:
    highlighted = _CITATION_RE.sub(
        lambda m: (
            '<span style="color:#1565C0;background:rgba(21,101,192,0.08);'
            'border-radius:3px;padding:1px 5px;font-size:0.88em;'
            f'font-weight:500;">{m.group()}</span>'
        ),
        text,
    )
    st.markdown(highlighted, unsafe_allow_html=True)


def render_sidebar(orch):
    with st.sidebar:
        st.title("GraphRAG Reddit Intelligence")
        st.markdown(
            "Hybrid **Knowledge Graph + Vector** search over Reddit discussions.\n\n"
            "Ask about trends, compare time periods, or explore who's saying what."
        )
        st.divider()

        stats = orch.get_stats()
        col1, col2 = st.columns(2)
        col1.metric("Vector chunks", stats["chunks_in_vector_db"])
        col2.metric("Graph posts", stats["posts_in_graph"])

        if stats["chunks_in_vector_db"] == 0:
            st.info("Knowledge base is empty — ask any question to start fetching Reddit data.")

        st.divider()

        st.subheader("Try asking:")
        examples = [
            "How has sentiment around LLMs changed in the last 6 months?",
            "What are the main concerns about AI safety being discussed?",
            "Who are the most influential voices on open-source AI?",
            "Compare discussions about RAG in Q1 2025 vs Q4 2024",
            "What emerging AI topics appeared in the last 3 months?",
        ]
        for ex in examples:
            if st.button(ex, key=f"ex_{ex[:20]}", use_container_width=True):
                st.session_state["pending_query"] = ex

        st.divider()


def render_chat(orch):
    st.header("Ask about Reddit discussions")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                _render_answer(msg["content"])
            else:
                st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"Sources ({len(msg['sources'])} posts)", expanded=False):
                    for src in msg["sources"]:
                        dt_str = ""
                        if src.get("timestamp"):
                            from datetime import datetime
                            dt_str = datetime.fromtimestamp(src["timestamp"]).strftime("%Y-%m-%d")
                        st.markdown(
                            f"**[{src['title'][:80]}]({src['url']})** "
                            f"| r/{src['subreddit']} | u/{src['author']} | {dt_str} | ↑{src['score']}"
                        )

    pending = st.session_state.pop("pending_query", None)
    user_input = st.chat_input("Ask about any topic discussed on Reddit...") or pending

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            status_box = st.empty()

            def cb(msg: str):
                status_box.info(f"⏳ {msg}")

            answer = orch.handle_query(user_input, progress_callback=cb)
            status_box.empty()

            _render_answer(answer.text)

            cols = st.columns(4)
            with cols[0]:
                st.caption(f"**Intent:** {answer.query_analysis.intent if answer.query_analysis else 'N/A'}")
            with cols[1]:
                st.caption(f"**Sources:** {len(answer.sources)}")
            with cols[2]:
                if answer.fetched_new_data:
                    st.caption(f"**Fetched:** {answer.new_posts_count} new posts from Reddit")
            with cols[3]:
                if answer.query_analysis and answer.query_analysis.topics:
                    st.caption(f"**Topics:** {', '.join(answer.query_analysis.topics[:3])}")

            if answer.sources:
                with st.expander(f"Sources ({len(answer.sources)} posts)", expanded=False):
                    for src in answer.sources:
                        dt_str = ""
                        if src.timestamp:
                            from datetime import datetime
                            dt_str = datetime.fromtimestamp(src.timestamp).strftime("%Y-%m-%d")
                        st.markdown(
                            f"**[{src.title[:80]}]({src.url})** "
                            f"| r/{src.subreddit} | u/{src.author} | {dt_str} | ↑{src.score} "
                            f"| via {src.source}"
                        )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer.text,
            "sources": [
                {
                    "title": s.title, "url": s.url, "subreddit": s.subreddit,
                    "author": s.author, "timestamp": s.timestamp, "score": s.score,
                }
                for s in answer.sources
            ],
        })


def main():
    orch = get_orchestrator()
    render_sidebar(orch)
    render_chat(orch)


main()
