import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import requests
from functools import wraps

load_dotenv()
original_request = requests.Session.request


@wraps(original_request)
def new_request(self, method, url, **kwargs):
    if "verify" not in kwargs:
        kwargs["verify"] = False
    return original_request(self, method, url, **kwargs)


requests.Session.request = new_request

if __name__ == "__main__":
    print("Reading...")
    loader = TextLoader(file_path="mediumblog1.txt", encoding="utf-8")
    documents = loader.load()

    print("Splitting...")
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)
    print(f"Chunks created: {len(texts)}")

    print("Embedding and indexing with FAISS...")
    embeddings = HuggingFaceEmbeddings(model_name="intfloat/e5-small-v2")

    # Build FAISS index
    db = FAISS.from_documents(texts, embeddings)

    # Optional: Save FAISS index locally
    db.save_local("faiss_index")

    print("Done")
