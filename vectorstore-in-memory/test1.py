import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.vectorstores import FAISS
import requests
from functools import wraps

original_request = requests.Session.request

@wraps(original_request)
def new_request(self, method, url, **kwargs):
    if 'verify' not in kwargs:
        kwargs['verify'] = False
    return original_request(self, method, url, **kwargs)

requests.Session.request = new_request

load_dotenv()

if __name__ == '__main__':

    prompt = """
        Given the context, 
        {context}
        
        you have to answer the following question:
        {question}
        
    """

    prompt_template = PromptTemplate(template=prompt, input_variables=["context", "question"])

    embeddings = HuggingFaceEmbeddings(model_name="intfloat/e5-small-v2")
    vectorstore = FAISS.load_local("quantum_faiss_lec", embeddings, allow_dangerous_deserialization=True)
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)

    q = "What is Quantum Entanglement ?"
    docs = vectorstore.similarity_search(q, k=3)
    context = ''

    for doc in docs:
        context += doc.page_content

    chain = prompt_template | llm | StrOutputParser()

    res = chain.invoke({"context": context, "question": "What is entanglement"})

    print(res)
