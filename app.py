import os

import httpx
import streamlit as st
from google.genai.errors import APIError

from retrieval import Retriever, select_quote

st.set_page_config(page_title="Clause search", layout="wide")
st.title("Contract evidence")
st.caption(
    "Search the sample agreements. Every result includes the exact source text and line numbers."
)


@st.cache_resource
def load():
    return Retriever()


engine = load()
source = st.selectbox(
    "Agreement", ["All agreements", *sorted({c.source for c in engine.clauses})]
)
q = st.text_input("Question", value="What monthly uptime is guaranteed?")
mode = st.radio("Retrieval", ["hybrid", "bm25", "vector"], horizontal=True)
short = st.checkbox(
    "Send the question and top clause to Gemini for a shorter quotation",
    disabled=not os.getenv("GOOGLE_API_KEY"),
)
opts = {"source": None if source == "All agreements" else source, "mode": mode}
clause = engine.evidence(q, **opts)
try:
    quote = select_quote(q, clause, os.getenv("GOOGLE_API_KEY") if short else None)
except (APIError, httpx.HTTPError, ValueError):
    st.warning("Quote selection unavailable. Showing the local passage.")
    quote = clause.text if clause else None
if quote:
    st.subheader(clause.title)
    st.text(quote)
    st.caption(clause.citation)
else:
    st.info("Insufficient evidence. Try specifying a clause or agreement.")
with st.expander("Inspect candidate clauses"):
    for h in engine.search(q, **opts):
        st.write(h.clause.citation)
        st.caption(f"Score {h.score:.3f} · term coverage {h.coverage:.0%}")
        st.text(h.clause.text)
