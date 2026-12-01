# LangchainIntro

First steps with LangChain: a small translator built step by step.

| File | What it shows |
|---|---|
| `simplemessage.py` | Calling the model with system + user messages |
| `simplemessagewithoutputparser.py` | Chaining the model with a parser to get plain text |
| `simplemessagewithtemplates.py` | Prompt templates with variables (`{language}`, `{text}`) |
| `serve.py` | Serving the chain as a REST API with LangServe |

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your API keys
```

`python serve.py` → open http://localhost:8000/chain/playground/
