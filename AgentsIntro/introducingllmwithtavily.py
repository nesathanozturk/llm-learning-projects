from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

# model: which OpenAI model to use (gpt-5-nano = the cheapest one)
# reasoning_effort: how long the model "thinks" before answering; "minimal" = fastest and cheapest
model = ChatOpenAI(model="gpt-5-nano", reasoning_effort="minimal")

# max_results: how many web results to return
search = TavilySearch(max_results=2)
tools = [search]

# bind_tools tells the model which tools it may use.
# The model only says "I want to search"; it doesn't run the search itself
model_with_tools = model.bind_tools(tools)

# response = model_with_tools.invoke([HumanMessage(content="Hi!")])
# print(response.tool_calls)  # -> [] : just saying hi needs no search


if __name__ == '__main__':
    response = model_with_tools.invoke([
        # Without this, the cheap model sometimes asks "should I search?" instead of calling the tool
        SystemMessage(content="Use the search tool for anything current, like weather. Don't ask first."),
        HumanMessage(content="What's the weather in istanbul?"),
    ])
    print(f"ContentString: {response.content}")
    # tool_calls = which tool the model wants to use and with what input
    print(f"ToolCalls: {response.tool_calls}")
