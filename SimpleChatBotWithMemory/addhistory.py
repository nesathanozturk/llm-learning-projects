from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.chat_history import (
    BaseChatMessageHistory,
    InMemoryChatMessageHistory,
)
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

# model: which OpenAI model to use (gpt-5-nano = the cheapest one)
# reasoning_effort: how long the model "thinks" before answering; "minimal" = fastest and cheapest
model = ChatOpenAI(model="gpt-5-nano", reasoning_effort="minimal")

# Keeps every chat's messages by its session_id (lost when the program stops)
store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Answer all questions to the best of your ability.",
        ),
        # The previous messages of the chat are placed here on every call
        # variable_name: the input key whose messages are inserted here
        MessagesPlaceholder(variable_name="messages"),
    ]
)
chain = prompt | model

# Which chat we are in; a new session_id starts a fresh chat
config = {"configurable": {"session_id": "firstChat"}}

# Adds memory to the chain: loads old messages before asking,
# and saves the new question + answer afterwards
# Arguments: the chain to wrap + a function that returns the history for a session_id
with_message_history = RunnableWithMessageHistory(chain, get_session_history)

if __name__ == "__main__":
    # Ctrl+C or Ctrl+D exits the chat
    try:
        while True:
            user_input = input("> ")
            response = with_message_history.invoke(
                [HumanMessage(content=user_input)],
                # config carries the session_id, so the right chat history is used
                config=config,
            )
            print(response.content)
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")
