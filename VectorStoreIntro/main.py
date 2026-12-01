from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()


# Document = the text (page_content) + extra info about it (metadata), e.g. its source
documents = [
    Document(
        page_content="Dogs are great companions, known for their loyalty and friendliness.",
        metadata={"source": "mammal-pets-doc"},
    ),
    Document(
        page_content="Cats are independent pets that often enjoy their own space.",
        metadata={"source": "mammal-pets-doc"},
    ),
    Document(
        page_content="Goldfish are popular pets for beginners, requiring relatively simple care.",
        metadata={"source": "fish-pets-doc"},
    ),
    Document(
        page_content="Parrots are intelligent birds capable of mimicking human speech.",
        metadata={"source": "bird-pets-doc"},
    ),
    Document(
        page_content="Rabbits are social animals that need plenty of space to hop around.",
        metadata={"source": "mammal-pets-doc"},
    ),
]

# Each text is turned into a list of numbers that represents its meaning (embedding)
# and saved in Chroma, a database that can search by meaning
vectorstore = Chroma.from_documents(
    documents,
    # embedding: the model that turns text into numbers (text-embedding-3-small = cheapest)
    embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
)

# Retriever: finds the texts closest in meaning to the question (k=1 -> only the best one)
# RunnableLambda turns a normal function into a chain step; bind(k=1) fixes the k argument
retriever = RunnableLambda(vectorstore.similarity_search).bind(k=1)

# print(retriever.batch(["cat", "shark"]))

# model: which OpenAI model to use (gpt-5-nano = the cheapest one)
# reasoning_effort: how long the model "thinks" before answering; "minimal" = fastest and cheapest
llm = ChatOpenAI(model="gpt-5-nano", reasoning_effort="minimal")

message = """
Answer this question using the provided context only.

{question}

Context:
{context}
"""

prompt = ChatPromptTemplate.from_messages([("human", message)])

# RAG: first find the related text (context), then give it to the model with the question.
# RunnablePassthrough just passes the question along unchanged
rag_chain = {"context": retriever, "question": RunnablePassthrough()} | prompt | llm

if __name__ == "__main__":
    response = rag_chain.invoke("tell me about cats")
    print(response.content)
