from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

# model: which OpenAI model to use (gpt-5-nano = the cheapest one)
# reasoning_effort: how long the model "thinks" before answering; "minimal" = fastest and cheapest
model = ChatOpenAI(model="gpt-5-nano", reasoning_effort="minimal")

# Saves the conversation after each step, so the agent remembers earlier messages
# InMemorySaver keeps it in RAM, so it is lost when the program stops
memory = InMemorySaver()

# max_results: how many web results to return
search = TavilySearch(max_results=2)
tools = [search]

# Tells the model to actually search instead of asking "should I look it up?"
SYSTEM_PROMPT = "Use the search tool for anything current, like weather or news. Don't ask first."

# system_prompt: fixed instructions; checkpointer: where the conversation is saved
agent_executor = create_agent(model, tools, system_prompt=SYSTEM_PROMPT, checkpointer=memory)

# thread_id = which conversation we are in; same id -> same memory
config = {"configurable": {"thread_id": "abc123"}}


if __name__ == '__main__':
    # Ctrl+C or Ctrl+D exits the chat
    try:
        while True:
            user_input = input(">")
            # stream() prints each step (thinking, searching, answering) as it happens
            for chunk in agent_executor.stream(
                    {"messages": [HumanMessage(content=user_input)]}, config
            ):
                print(chunk)
                print("----")
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")
