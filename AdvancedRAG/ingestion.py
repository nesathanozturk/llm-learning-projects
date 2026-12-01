from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Our own knowledge: questions about these 3 blog posts are answered from here
urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]


def load_and_split():
    docs = [WebBaseLoader(url).load() for url in urls]
    docs_list = [item for sublist in docs for item in sublist]

    # Split into small pieces of ~250 tokens (a token is about 3/4 of a word)
    # chunk_overlap=0: pieces don't share any text
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=250, chunk_overlap=0
    )
    return text_splitter.split_documents(docs_list)


# The database is saved in the .chroma folder, so it is reused on later runs
vectorstore = Chroma(
    # collection_name: like a table name inside the database
    collection_name="rag-chroma",
    # persist_directory: the folder where it is saved on disk
    persist_directory="./.chroma",
    # embedding_function: the model that turns text into numbers
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
)

# Build the index only once (downloading + embedding costs time and money)
if not vectorstore.get(limit=1)["ids"]:
    vectorstore.add_documents(load_and_split())

retriever = vectorstore.as_retriever()
