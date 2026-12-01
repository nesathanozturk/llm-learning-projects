from dotenv import load_dotenv
from langchain_tavily import TavilySearch

load_dotenv()  # needs TAVILY_API_KEY

# Tavily: a web search made for AI apps; max_results = how many results to return
search = TavilySearch(max_results=2)
# A "tool" is something the model can choose to use (here: web search)
tools = [search]

if __name__ == '__main__':
    # "query": the text to search on the web
    search_results = search.invoke({"query": "what is the weather in istanbul?"})
    print(search_results)
