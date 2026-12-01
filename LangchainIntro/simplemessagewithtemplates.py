from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# model: which OpenAI model to use (gpt-5-nano = the cheapest one)
# reasoning_effort: how long the model "thinks" before answering; "minimal" = fastest and cheapest
model = ChatOpenAI(model="gpt-5-nano", reasoning_effort="minimal")

# {language} and {text} are blanks we fill in when we run the chain
system_prompt = "Translate the following into {language}"
# from_messages takes (role, text) pairs: "system" = instructions, "user" = the user's message
prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt), ("user", "{text}")
    ]
)
parser = StrOutputParser()

# Order: fill the template -> ask the model -> take only the text
chain = prompt_template | model | parser

if __name__ == "__main__":
    print(chain.invoke({
        "language": "italian",
        "text": "Hello world!"
    }))
