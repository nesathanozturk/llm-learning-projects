# SimpleChatBotWithMemory

A terminal chatbot that remembers the conversation.

| File | What it shows |
|---|---|
| `startwithouthistory.py` | The model has no memory by itself; we pass old messages manually |
| `addhistory.py` | Automatic chat history per session |
| `historywithstreaming.py` | Same, but the answer is streamed piece by piece |

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your API keys
```

Exit the chat with Ctrl+C.
