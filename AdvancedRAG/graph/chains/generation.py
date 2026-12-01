from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

# model: which OpenAI model to use (gpt-5-nano = the cheapest one)
# reasoning_effort: how long the model "thinks" before answering; "minimal" = fastest and cheapest
llm = ChatOpenAI(model="gpt-5-nano", reasoning_effort="minimal")

# Standard RAG prompt (same text as "rlm/rag-prompt" on LangChain Hub)
prompt = ChatPromptTemplate.from_messages([
    ("human",
     "You are an assistant for question-answering tasks. Use the following pieces of "
     "retrieved context to answer the question. If you don't know the answer, just say "
     "that you don't know. Use three sentences maximum and keep the answer concise.\n"
     "Question: {question} \nContext: {context} \nAnswer:"),
])

generation_chain = prompt | llm | StrOutputParser()
