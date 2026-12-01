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
        # variable_name: the input key whose messages are inserted here
        MessagesPlaceholder(variable_name="messages"),
    ]
)
chain = prompt | model
config = {"configurable": {"session_id": "firstChat"}}

# Our input is a dict, so we say which key holds the new message
with_message_history = RunnableWithMessageHistory(
    chain, get_session_history, input_messages_key="messages"
)

if __name__ == "__main__":
    # Ctrl+C or Ctrl+D exits the chat
    try:
        while True:
            user_input = input("> ")
            # stream() prints the answer piece by piece as it is written ("|" shows each piece)
            for r in with_message_history.stream(
                    {
                        "messages": [HumanMessage(content=user_input)]
                    },
                    config=config,
            ):
                print(r.content, end="|", flush=True)
            print()
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")
