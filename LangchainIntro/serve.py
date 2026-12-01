from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from fastapi import FastAPI
from langserve import add_routes

load_dotenv()

# model: which OpenAI model to use (gpt-5-nano = the cheapest one)
# reasoning_effort: how long the model "thinks" before answering; "minimal" = fastest and cheapest
model = ChatOpenAI(model="gpt-5-nano", reasoning_effort="minimal")
system_prompt = "Translate the following into {language}"
prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt), ("user", "{text}")
    ]
)
parser = StrOutputParser()
chain = prompt_template | model | parser

# title / description / version: shown on the auto-generated API docs page (/docs)
app = FastAPI(
    title="Translator App",
    description="Translation Chat Bot",
    version="1.0.0",
)

# Turns the chain into a web API at /chain.
# Try it in the browser: http://localhost:8000/chain/playground/
add_routes(
    app,
    chain,
    # path: the URL prefix for this chain's endpoints
    path="/chain"
)

if __name__ == "__main__":
    import uvicorn
    # host="localhost": only reachable from this computer; port: the address number (8000)
    uvicorn.run(app, host="localhost", port=8000)
