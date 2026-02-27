from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
import requests
from functools import wraps
from langchain import hub



load_dotenv()

original_request = requests.Session.request

@wraps(original_request)
def new_request(self, method, url, **kwargs):
    if 'verify' not in kwargs:
        kwargs['verify'] = False
    return original_request(self, method, url, **kwargs)

requests.Session.request = new_request

if __name__ == "__main__":
    #print("Hello World")
    path = './quantum.pdf'
    loader = PyPDFLoader(file_path=path)
    documents = loader.load()
    text_splitter = CharacterTextSplitter(chunk_size= 1000, chunk_overlap= 30, separator= '/n')
    docs = text_splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name="intfloat/e5-small-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local("quantum_faiss_lec")


    new_vectorstore = FAISS.load_local("quantum_faiss_lec", embeddings, allow_dangerous_deserialization=True)
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)

    retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)
    retrival_chain = create_retrieval_chain(
        retriever=vectorstore.as_retriever(), combine_docs_chain=combine_docs_chain
    )

    res = retrival_chain.invoke({"input": "What is this paper about"})
    print(res["answer"])

    # query = "What is quantum entanglement?"
    # docs = vectorstore.similarity_search(query, k=3)
    # print(docs)
