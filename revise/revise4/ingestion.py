from dotenv import load_dotenv
from preventssherror import prevent_ssl_error
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.documents import Document
from typing import List
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

def ingest_documents(file_path: str):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    text_splitter = CharacterTextSplitter(chunk_size= 2000, chunk_overlap= 120, separator= '/n')
    docs = text_splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(f"vector_dbs/faiss_rag_{file_path.split('/')[-1].split('.')[0]}")

def ingest_text_files(file_path: str):
    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()
    text_splitter = CharacterTextSplitter(chunk_size= 1000, chunk_overlap= 30, separator= '/n')
    docs = text_splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(f"vector_dbs/faiss_rag_book_descriptions")

if __name__ == "__main__":
    load_dotenv()
    prevent_ssl_error()
    print("Ingesting Book PDFs...")
    for file in os.listdir("./bookspdfs"):
        if file.endswith(".pdf"):
            ingest_documents(f"./bookspdfs/{file}")
            print(f"Ingested {file} successfully")
    print("Ingesting Book PDFs successfully")
    print("Ingesting book descriptions...")
    ingest_text_files("./bookspdfs/books_descriptions.txt")
    print("Book descriptions ingested successfully")