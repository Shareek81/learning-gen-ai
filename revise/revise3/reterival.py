from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from preventssherror import prevent_ssl_error
from typing import List
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.embeddings import HuggingFaceEmbeddings

def format_docs(docs: List[Document]) -> str:
    return "\n".join([doc.page_content for doc in docs])

def answer_query(query: str):
    
    prompt = """
        You are a helpful assistant that can answer questions about the following text:
        {text}
        Question: {question}
    """
    prompt_template = PromptTemplate(template=prompt, input_variables=["text", "question"])

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    vectorstore = FAISS.load_local("faiss_rag_learn", embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever()
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    chain = (
        {
            "text": retriever | format_docs, 
            "question": RunnablePassthrough()
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )
    response = chain.invoke(query)
    return response

if __name__ == "__main__":
    load_dotenv()
    prevent_ssl_error()
    response = answer_query("What is the content of the book?")
    print(response)