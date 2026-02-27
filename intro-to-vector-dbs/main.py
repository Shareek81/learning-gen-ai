import os
from dotenv import load_dotenv
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.summarize.refine_prompts import prompt_template
from langchain_core.prompts import PromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain import hub
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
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

def format_docs(docs):
    return ":\n\n".join(doc.page_content for doc in docs)

if __name__ == "__main__":
    # print("Retrieving...")
    #

    embeddings = HuggingFaceEmbeddings(model_name="intfloat/e5-small-v2")
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
    #
    query = "Who is Khaliya sister ?"
    # # prompt_template = Prompt Template(template=query, input_variables=[])
    # # chain = prompt_template | llm
    # # result = chain.invoke(input={})
    # # print(result.content)
    vectorstore = FAISS.load_local(
         "faiss_index", embeddings, allow_dangerous_deserialization=True
    )
    #
    # retrival_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    # print(retrival_qa_chat_prompt)
    # combine_docs_chain = create_stuff_documents_chain(llm, retrival_qa_chat_prompt)
    # retrival_chain = create_retrieval_chain(
    #     retriever=vectorstore.as_retriever(), combine_docs_chain=combine_docs_chain
    # )
    #
    # result = retrival_chain.invoke(input={"input": query})
    # print(result)

    custom_template = """Use the following piece of context to answer the question at the end.
        If you don't know the answer, just say you don't know, don't try to make up an answer.
        Use three statements maximum and keep the answer as concise as possible.
        Always say "thanks for asking!" at the end of the answer.

        {context}

        Question: {question}

        Helpful Answer:"""

    cust_rag_prompt = PromptTemplate(template=custom_template)
    rag_chain = (
        {"context": vectorstore.as_retriever() | format_docs, "question": RunnablePassthrough()}
        | cust_rag_prompt
        | llm
    )

    res = rag_chain.invoke(query)
    print(res)


