from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()  # reads OPENAI_API_KEY from .env

# model: which OpenAI model to use (gpt-5-nano = the cheapest one)
# reasoning_effort: how long the model "thinks" before answering; "minimal" = fastest and cheapest
# (Older models used temperature instead: 0 = same answer every time, higher = more creative.
#  gpt-5 models don't support temperature, so we don't set it.)
model = ChatOpenAI(model="gpt-5-nano", reasoning_effort="minimal")

# SystemMessage = instructions for the model (how to behave)
# HumanMessage = what the user types
messages = [
    SystemMessage(content="Translate the following from English to Italian"),
    HumanMessage(content="Hi"),
]

if __name__ == "__main__":
    # The answer comes back as a message object; the text itself is in response.content
    response = model.invoke(messages)
    print(response)
