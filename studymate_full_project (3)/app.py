import streamlit as st
from studymate.pdf_utils import extract_text_from_pdf
from studymate.text_processing import chunk_text
from studymate.embeddings import EmbeddingBackend
from studymate.retriever import HybridRetriever
from studymate.watsonx_client import WatsonxLLM
import tempfile

st.set_page_config(page_title="StudyMate", layout="wide")
st.title("📘 StudyMate — AI-powered Academic Assistant")

uploaded_files = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    texts = []
    for file in uploaded_files:
        text = extract_text_from_pdf(file.read())
        texts.append(text)

    full_text = "\n".join(texts)
    st.success("PDFs processed successfully!")

    # Chunking
    chunks = chunk_text(full_text)
    embedder = EmbeddingBackend()
    retriever = HybridRetriever(embedder)
    retriever.build_index(chunks)

    # Question input
    query = st.text_input("Ask a question about the documents:")
    if query:
        results = retriever.search(query)
        ctx = "\n".join([r["text"] for r in results])

        # Call Watsonx LLM
        llm = WatsonxLLM()
        answer = llm.ask(query, ctx)
        st.markdown("### Answer:")
        st.write(answer)
