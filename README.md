# AI-Powered Smart Recruitment RAG Chatbot

This project compares a candidate resume with a job description and answers questions using a RAG-based chatbot.

## Features
- Resume and job description analysis
- Skill matching
- Missing skill identification
- Candidate suitability checking
- ChatGPT-like Streamlit chatbot interface

## Tech Stack
Python, Streamlit, NumPy, Sentence Transformers, Embeddings, Vector Search, RAG

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Configure `.env` file (see `.env.example`).
3. Run ingestion: `python ingest.py`
4. Start chatbot (Streamlit): `streamlit run streamlit_app.py`
5. Start API (FastAPI): `uvicorn api.main:app --reload`
6. Run Tests: `pytest`

## Author
Dhanapriya Giddaluru
