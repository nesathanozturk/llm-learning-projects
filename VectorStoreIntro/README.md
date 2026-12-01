# VectorStoreIntro

Searching texts by meaning with a vector store (Chroma), then a tiny RAG chain.

| File | What it shows |
|---|---|
| `vectorstoreintro.py` | Storing documents and searching them by meaning |
| `main.py` | Answering a question using only the best-matching document |

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your API keys
```
