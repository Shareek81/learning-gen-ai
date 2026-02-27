from dotenv import load_dotenv
from preventssherror import prevent_ssl_error
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


load_dotenv()
prevent_ssl_error()


urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/"
]

docs = [WebBaseLoader(url).load() for url in urls]
docs_list = [item for sublist in docs for item in sublist]
#print(docs_list)

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size = 250, chunk_overlap = 0)
docs_splits = text_splitter.split_documents(docs_list)

#!/usr/bin/env python3
import os, ssl, sys

# MUST be first - before any imports
ssl._create_default_https_context = ssl._create_unverified_context
os.environ.update({'CURL_CA_BUNDLE': '', 'REQUESTS_CA_BUNDLE': '', 'SSL_CERT_FILE': ''})

# Patch httpx immediately
import httpx
_o = httpx.Client.__init__
httpx.Client.__init__ = lambda s, *a, **k: _o(s, *a, **{**k, 'verify': False})

embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

# vectorstore = Chroma.from_documents(
#     documents=docs_splits,
#     collection_name="rag-chroma",
#     embedding=embeddings,
#     persist_directory= "./.chroma"
# )

retriever = Chroma(
    collection_name="rag-chroma",
    persist_directory="./.chroma",
    embedding_function=embeddings,
).as_retriever()