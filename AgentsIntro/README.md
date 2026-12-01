# AgentsIntro

An agent that can search the web (Tavily) to answer questions.

| File | What it shows |
|---|---|
| `startwithusingtavily.py` | Using the Tavily search tool directly |
| `introducingllmwithtavily.py` | The model *asking* to use a tool (tool calls) |
| `agentwithllmwithtavily.py` | An agent that actually runs the tool and answers |
| `agentwithmemory.py` | Agent that remembers the conversation |

Needs a free Tavily key: https://tavily.com

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your API keys
```
