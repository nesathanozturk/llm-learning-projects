import bs4
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# model: which OpenAI model to use (gpt-5-nano = the cheapest one)
# reasoning_effort: how long the model "thinks" before answering; "minimal" = fastest and cheapest
llm = ChatOpenAI(model="gpt-5-nano", reasoning_effort="minimal")


# 1) Load: download the blog post, keeping only its title and main text
loader = WebBaseLoader(
    # web_paths: the pages to download
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    # bs_kwargs: settings for BeautifulSoup (the HTML reader);
    # parse_only keeps only the HTML parts with these CSS classes
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(
            class_=("post-content", "post-title", "post-header")
        )
    ),
)
docs = loader.load()

# 2) Split: cut it into 1000-character pieces; 200 characters overlap
#    so a sentence at the edge isn't lost
# "Recursive": tries to split at paragraphs first, then sentences, then words
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

# 3) Store: save each piece in Chroma so it can be searched by meaning
vectorstore = Chroma.from_documents(
    documents=splits, embedding=OpenAIEmbeddings(model="text-embedding-3-small")
)

# 4) Search: finds the pieces most related to the question
# By default it returns the 4 best matches
retriever = vectorstore.as_retriever()

# Standard RAG prompt (same text as "rlm/rag-prompt" on LangChain Hub)
prompt = ChatPromptTemplate.from_messages([
    ("human",
     "You are an assistant for question-answering tasks. Use the following pieces of "
     "retrieved context to answer the question. If you don't know the answer, just say "
     "that you don't know. Use three sentences maximum and keep the answer concise.\n"
     "Question: {question} \nContext: {context} \nAnswer:"),
])


def format_docs(docs):
    # Joins the retrieved chunks into one text block for the prompt
    return "\n\n".join(doc.page_content for doc in docs)


# 5) Answer: find related pieces -> put them in the prompt -> model answers -> take the text
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

if __name__ == "__main__":
    for chunk in rag_chain.stream("What is Task Decomposition?"):
        print(chunk, end="", flush=True)
    print()
