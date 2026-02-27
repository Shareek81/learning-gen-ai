from typing import List, Dict, Any

from dotenv import load_dotenv
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain.chains.retrieval import create_retrieval_chain
from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from sympy.physics.units import temperature
import requests
from functools import wraps
import warnings


warnings.filterwarnings("ignore")

load_dotenv()

original_request = requests.Session.request

@wraps(original_request)
def new_request(self, method, url, **kwargs):
    if 'verify' not in kwargs:
        kwargs['verify'] = False
    return original_request(self, method, url, **kwargs)

requests.Session.request = new_request

def run_llm(query: str, chat_history: List[Dict[str, Any]] = []):
    embeddings = HuggingFaceEmbeddings(model_name="intfloat/e5-small-v2")
    docsearch = Chroma(persist_directory="C:\\Users\\MohamedKamalSharee\\Documents\\LangChainCourse\\documentation-helper\\chroma_db", embedding_function= embeddings)
    chat = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)

    retriever = docsearch.as_retriever()
    retrival_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")

    rephrase_prompt = hub.pull("langchain-ai/chat-langchain-rephrase")
    history_award_retriever = create_history_aware_retriever(
        llm = chat,
        retriever = retriever,
        prompt = rephrase_prompt
    )

    stuff_documents_chain = create_stuff_documents_chain(chat, retrival_qa_chat_prompt)

    qa = create_retrieval_chain(retriever=history_award_retriever, combine_docs_chain= stuff_documents_chain)

    result = qa.invoke(input={"input": query, "chat_history": chat_history})
    new_result = {
        "query": result["input"],
        "result": result["answer"],
        "source_documents": result["context"]
    }
    return new_result


if __name__ == '__main__':
    res = run_llm(query="What is LangChain Agent?")
    print(res["result"])