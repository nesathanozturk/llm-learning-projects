# LLM Learning Projects

Projects I built while learning to develop LLM apps with LangChain, LangGraph and the OpenAI API.
Ordered from basic to advanced:

| # | Project | Topic |
|---|---|---|
| 1 | [LangchainIntro](LangchainIntro) | Messages, prompt templates, chains, LangServe API |
| 2 | [SimpleChatBotWithMemory](SimpleChatBotWithMemory) | Chat history & streaming |
| 3 | [VectorStoreIntro](VectorStoreIntro) | Embeddings, Chroma, semantic search |
| 4 | [RAGIntro](RAGIntro) | Retrieval-Augmented Generation over a web page |
| 5 | [AgentsIntro](AgentsIntro) | Tool calling, ReAct agents, agent memory (Tavily search) |
| 6 | [AdvancedRAG](AdvancedRAG) | Self-checking RAG flow with LangGraph |
| 7 | [ChatbotWithAssistants](ChatbotWithAssistants) | Support bot with file search + Airtable CRM (Flask) |

All projects use `gpt-5-nano` (the cheapest OpenAI model) and `text-embedding-3-small`.
Each folder is independent: it has its own `requirements.txt`, `.env.example` and README. Python 3.14.
