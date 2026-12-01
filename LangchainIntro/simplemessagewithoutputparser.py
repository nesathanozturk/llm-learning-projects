from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# model: which OpenAI model to use (gpt-5-nano = the cheapest one)
# reasoning_effort: how long the model "thinks" before answering; "minimal" = fastest and cheapest
model = ChatOpenAI(model="gpt-5-nano", reasoning_effort="minimal")
messages = [
    SystemMessage(content="Translate the following from English to Italian"),
    HumanMessage(content="Hi"),
]

# Takes the model's answer and gives back only the text
parser = StrOutputParser()

# "|" connects steps: the model's answer goes straight into the parser
chain = model | parser

if __name__ == "__main__":
    print(chain.invoke(messages))
