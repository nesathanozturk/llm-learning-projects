from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()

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

if __name__ == "__main__":
    vectorstore = Chroma.from_documents(
        documents,
        # embedding: the model that turns text into numbers (text-embedding-3-small = cheapest)
        embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
    )
    # Searches by meaning, not exact words: "cat" finds the sentence about cats
    # k: how many results to return
    for doc in vectorstore.similarity_search("cat", k=2):
        print(doc.metadata["source"], "->", doc.page_content)
