"""Interactive demonstration. Run: streamlit run app.py"""

from hashlib import sha256
import os
from pathlib import Path

import streamlit as st

from hybrid_rag.documents import corpus_fingerprint, load_documents
from hybrid_rag.environment import load_project_env
from hybrid_rag.generation import DEFAULT_MODEL, answer_question
from hybrid_rag.index import HybridIndex

load_project_env()

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/documents"
INDEX = ROOT / "storage/index"

st.set_page_config(page_title="Hybrid RAG | Northbridge", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding model and indexes…")
def get_index(manifest_digest, document_digest):
    # Both digests are cache keys: edited documents and rebuilt indexes invalidate it.
    return HybridIndex.load(INDEX, data_dir=DATA)


st.title("Hybrid RAG · University Handbook")
st.write("See keyword search and semantic search combine to find evidence, then answer with source citations.")

with st.sidebar:
    st.header("Run settings")
    generator = st.selectbox("Answer mode", ["openai", "extractive"],
                             help="OpenAI generates an answer through the API. Extractive previews evidence without an API call.")
    model = None
    if generator == "openai":
        model = st.text_input("OpenAI model", value=os.getenv("OPENAI_MODEL") or DEFAULT_MODEL)
        st.caption("Your question and retrieved excerpts are sent to OpenAI. API usage requires credits.")
    mode = st.selectbox("Retrieval method", ["hybrid", "bm25", "dense"])
    top_k = st.slider("Excerpts sent to the answer step", 1, 8, 4)
    dense_weight = st.slider("Semantic weight in fusion", 0.0, 1.0, 0.5, 0.05)
    st.caption("Keyword weight = 1 − semantic weight. Each branch supplies up to 10 candidates.")
    min_similarity = st.slider("Minimum relevance similarity", 0.0, 0.8, 0.30, 0.01,
                               help="Heuristic abstention threshold; this is not a confidence probability.")
    if st.button("Build / rebuild index", type="primary", use_container_width=True):
        try:
            with st.spinner("Processing documents and building both indexes…"):
                HybridIndex.build(DATA, INDEX)
            get_index.clear()
            st.session_state.pop("result", None)
            st.success("Both indexes are ready.")
        except (ValueError, OSError, RuntimeError) as error:
            st.error(str(error))

if not (INDEX / "manifest.json").exists():
    st.info("Start by clicking ‘Build / rebuild index’ in the sidebar. The first run downloads the embedding model.")
    st.stop()

try:
    docs = load_documents(DATA)
    digest = sha256((INDEX / "manifest.json").read_bytes()).hexdigest()
    index = get_index(digest, corpus_fingerprint(docs))
except (ValueError, OSError, RuntimeError) as error:
    st.error(str(error))
    st.stop()

counts = st.columns(3)
counts[0].metric("Documents", index.manifest["document_count"])
counts[1].metric("Indexed excerpts", index.manifest["chunk_count"])
counts[2].metric("Vector dimensions", index.manifest["dimensions"])

with st.form("question_form"):
    question = st.text_input("Ask the handbook", value="Can I withdraw in week six, and would any tuition be refunded?")
    submitted = st.form_submit_button("Retrieve and answer", type="primary")

if submitted:
    st.session_state.pop("result", None)
    try:
        with st.spinner("Retrieving evidence and preparing the answer…"):
            rankings = index.search(question, top_k=top_k, dense_weight=dense_weight)
            answer = answer_question(question, rankings[mode], generator, min_similarity, model)
        st.session_state["result"] = {"question": question, "rankings": rankings,
                                      "answer": answer, "mode": mode, "weight": dense_weight}
    except (ValueError, OSError, RuntimeError) as error:
        st.error(str(error))

answer_tab, ranking_tab, processing_tab, prompt_tab = st.tabs(["Answer & evidence", "Compare retrieval", "Document processing", "LLM prompt"])
result = st.session_state.get("result")

with answer_tab:
    if result:
        answer = result["answer"]
        gate = f" · gate passed by {answer.gate_passed_by}" if answer.gate_passed_by else ""
        st.caption(f"Question: {result['question']} · {result['mode']} · {answer.generator} · semantic weight {result['weight']}{gate}")
        st.markdown(answer.text)
        if answer.warning:
            st.warning(answer.warning)
        if answer.abstained_by == "model":
            st.info("The LLM read the retrieved excerpts and found no answer in them.")
        elif answer.abstained_by == "relevance_gate":
            st.info("The **relevance gate stopped** this question before any LLM call because :red[**minimum similarity threshold**] was not met.")
        if answer.generator == "extractive":
            st.info("This is an evidence preview. Select OpenAI for an LLM-generated answer.")
        for source in answer.sources:
            with st.expander(f"[{source['label']}] {source['source']} · {source['section']}"):
                st.write(source["text"])
                st.caption(f"Chunk: {source['chunk_id']}")
    else:
        st.write("Submit a question to see an answer and its source excerpts.")

with ranking_tab:
    st.caption("BM25, cosine similarity and fusion scores use different scales. Fusion scores are not probabilities.")
    if result:
        for column, retrieval in zip(st.columns(3), ["bm25", "dense", "hybrid"]):
            with column:
                st.subheader(retrieval.upper())
                if retrieval == "hybrid":
                    st.caption(":red[**final hybrid score using RRF (Reciprocal Rank Fusion)**]")
                for rank, hit in enumerate(result["rankings"][retrieval], 1):
                    st.markdown(f"**{rank}. {hit.chunk.section}**")
                    st.caption(hit.chunk.source)
                    st.write(f"Score {hit.score:.5f} · BM25 {hit.bm25_score:.2f} · cosine {hit.cosine_score:.3f}")
                    st.caption(f"Branch ranks: keyword {hit.bm25_rank}, semantic {hit.dense_rank}")
                    with st.expander("Read excerpt"):
                        st.write(hit.chunk.text)

with processing_tab:
    st.write("UTF-8 Markdown / text → normalized text → heading sections → overlapping tokenizer windows → BM25 postings and normalized dense vectors.")
    st.json(index.manifest)
    selected_source = st.selectbox("Inspect a processed document", [doc.source for doc in docs])
    selected = next(doc for doc in docs if doc.source == selected_source)
    with st.expander("Original normalized document"):
        st.text(selected.text)
    for chunk in index.chunks:
        if chunk.source == selected_source:
            with st.expander(f"{chunk.section} · body tokens {chunk.token_start}–{chunk.token_end}"):
                st.write(chunk.text)
                st.caption(f"Chunk {chunk.id}; end token is exclusive")

with prompt_tab:
    if result:
        st.caption("These exact messages are sent to OpenAI in API mode. A question stopped by the relevance gate sends no messages.")
        st.json(result["answer"].messages)
    else:
        st.write("Submit a question to inspect its grounded prompt.")
