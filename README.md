# Invest Telangana Global Summit 2026 — Hybrid RAG Assistant

## Project structure

- `data/`: Place the reference PDF here.
- `vectorstore/`: Generated vector database files.
- `ingestion.py`: PDF loading, fixed-size chunking, embeddings, and storage.
- `retrieval.py`: Dense + BM25 hybrid retrieval and answer generation.
- `app.py`: Streamlit user interface.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies: `python -m pip install -r requirements.txt`
3. Add your Gemini API key to `.env`.
4. Place `Invest Telangana Global Summit 2026 Report.pdf` in `data/`.
5. Run ingestion: `python ingestion.py`
6. Start the app: `python -m streamlit run app.py`

Never commit `.env` or your API key to GitHub.
