# StudyMate — AI-Powered PDF Q&A

StudyMate enables students to upload PDFs (textbooks, notes, research papers) and ask questions in natural language.
It retrieves relevant context using FAISS + embeddings and generates answers with IBM Watsonx Mixtral.

## Features
- Conversational Q&A from academic PDFs
- Accurate text extraction with PyMuPDF
- Semantic search with FAISS
- Answer generation with Watsonx Mixtral
- Streamlit UI

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and set IBM credentials
3. Run: `streamlit run app.py`
