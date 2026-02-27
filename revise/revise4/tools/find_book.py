from dotenv import load_dotenv
from preventssherror import prevent_ssl_error
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from typing import List
from langchain_core.documents import Document
import os

def format_docs(docs: List[Document]):
    return "\n".join([doc.page_content for doc in docs])

def get_book_list():
    folder_path = "./bookspdfs"
    filenames = [
        os.path.splitext(file)[0]
        for file in os.listdir(folder_path)
        if os.path.isfile(os.path.join(folder_path, file))
        and file.lower().endswith(".pdf")
    ]
    return ", ".join(filenames) 

def find_book(query: str):
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    vectosstore = FAISS.load_local("./vector_dbs/faiss_rag_book_descriptions", embeddings, allow_dangerous_deserialization=True)

    prompt ="""
        You are a helpful assistant that can find books based on a query.
        Query: {query}
        Books: {book_list}
        Context: {context}
        Don't change the format of book name (lower case and hyphenated).
        Return the name of thebook that best matches the query. Only return the name of the book, no other text. 
    """
    prompt_template = PromptTemplate(template=prompt, input_variables=["query", "context"], partial_variables={"book_list": get_book_list()})
    retriever = vectosstore.as_retriever()
    chain = (
        {
            "context": retriever | format_docs,
            "query": RunnablePassthrough()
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
    print(find_book("What is quantum mechanics?"))