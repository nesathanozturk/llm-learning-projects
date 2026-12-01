from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

# model: which OpenAI model to use (gpt-5-nano = the cheapest one)
# reasoning_effort: how long the model "thinks" before answering; "minimal" = fastest and cheapest
model = ChatOpenAI(model="gpt-5-nano", reasoning_effort="minimal")

# The model has no memory: in two separate calls it forgets your name
# print(model.invoke([HumanMessage(content="Hello, my name is Alex")]))
# print(model.invoke([HumanMessage(content="What's my name?")]))


if __name__ == "__main__":
    # To "remember", we send the earlier messages again together with the new question
    response = model.invoke(
        [
            HumanMessage(content="Hi! I'm Alex"),
            AIMessage(content="Hello Alex! How can I assist you today?"),
            HumanMessage(content="What's my name?"),
        ]
    )
    print(response.content)
