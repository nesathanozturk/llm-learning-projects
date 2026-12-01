# ChatbotWithAssistants

A customer support chatbot API that answers from `knowledge.docx` and saves leads to Airtable.
Uses the OpenAI Responses API (file search + function calling) behind a Flask server.

- `GET /start` → `{"thread_id": "..."}` starts a new conversation
- `POST /chat` with `{"thread_id": "...", "message": "..."}` → `{"response": "..."}`

`agent-template/` holds a Voiceflow template that calls these two endpoints.

**Airtable:** create a base with a `Leads` table (columns: Name, CompanyName, Email, Phone),
then put your API key and base ID into `.env`.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your API keys
```

`python main.py` → server runs on port 8080
