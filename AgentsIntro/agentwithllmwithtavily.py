from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

load_dotenv()

# model: which OpenAI model to use (gpt-5-nano = the cheapest one)
# reasoning_effort: how long the model "thinks" before answering; "minimal" = fastest and cheapest
model = ChatOpenAI(model="gpt-5-nano", reasoning_effort="minimal")

# max_results: how many web results to return
search = TavilySearch(max_results=2)
tools = [search]

# Tells the model to actually search instead of asking "should I look it up?"
SYSTEM_PROMPT = "Use the search tool for anything current, like weather or news. Don't ask first."

# Agent = the model thinks -> uses a tool -> reads the result -> repeats until it can answer.
# Unlike bind_tools alone, the agent actually runs the tools for the model.
# system_prompt: fixed instructions the agent follows in every conversation
agent_executor = create_agent(model, tools, system_prompt=SYSTEM_PROMPT)

if __name__ == '__main__':
    response = agent_executor.invoke(
        {"messages": [HumanMessage(content="whats the weather in istanbul?")]}
    )
    # Shows each step: question -> tool request -> search result -> final answer
    for message in response["messages"]:
        message.pretty_print()
