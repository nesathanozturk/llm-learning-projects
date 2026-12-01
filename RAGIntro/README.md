# RAGIntro

RAG (Retrieval-Augmented Generation) over a blog post: load → split → store → search → answer.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your API keys
```

`python main.py`
