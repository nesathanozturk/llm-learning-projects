from typing import Any, Dict

from langchain_core.documents import Document
from langchain_tavily import TavilySearch

from graph.state import GraphState

# max_results: how many web results to return
web_search_tool = TavilySearch(max_results=3)


def web_search(state: GraphState) -> Dict[str, Any]:
    print("---WEB SEARCH---")
    question = state["question"]
    # May be empty if the question came straight here without searching our documents
    documents = state.get("documents")

    response = web_search_tool.invoke({"query": question})
    # Combine all search results into one text and add it to the documents
    web_results = "\n".join([r["content"] for r in response["results"]])
    web_results = Document(page_content=web_results)
    if documents is not None:
        documents.append(web_results)
    else:
        documents = [web_results]
    return {"documents": documents, "question": question}
