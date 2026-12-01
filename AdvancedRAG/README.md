# AdvancedRAG

A self-checking RAG flow built with LangGraph.

![graph](graph.png)

1. **Route** – questions about agents / prompt engineering / adversarial attacks go to the local vector store, everything else to web search.
2. **Grade documents** – irrelevant results are dropped; if any were irrelevant, a web search is added.
3. **Generate** an answer.
4. **Check the answer** – made up? → generate again. Doesn't answer the question? → web search.

`ingestion.py` downloads 3 blog posts and saves them to `.chroma/` on the first run only.

Needs a free Tavily key: https://tavily.com

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your API keys
```

`python main.py`
