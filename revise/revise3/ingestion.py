from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from preventssherror import prevent_ssl_error


def load_pdf_documents(file_path: str) -> List[Document]:
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    text_splitter = CharacterTextSplitter(chunk_size= 1000, chunk_overlap= 30, separator= '/n')
    docs = text_splitter.split_documents(documents)
    return docs

def ingest_documents(docs: List[Document]):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local("faiss_rag_learn")
    


if __name__ == "__main__":
    load_dotenv()
    prevent_ssl_error()
    docs = load_pdf_documents("./a-brief-history-of-time.pdf")
    ingest_documents(docs)