from dotenv import load_dotenv
from preventssherror import prevent_ssl_error
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import List
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def format_docs(docs: List[Document]):
    return "\n".join([doc.page_content for doc in docs])

def answer_from_book(query: str, book_name: str):

    prompt = """
        You are a helpful assistant that can answer question from the following text:
        {context}
        Question: {question}
        Book: {book_name}
        Return the answer to the question. 
        Output format:
        Book: <book_name>
        <answer for the question>
        Example:
        Book: A Brief History of Time
        A Brief History of Time is a popular science book in which Stephen Hawking explains complex concepts of cosmology in a way that non-scientists can understand.
    """
    prompt_template = PromptTemplate(template=prompt, input_variables=["context", "question"], partial_variables={"book_name": book_name})
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectosstore = FAISS.load_local(f"./vector_dbs/faiss_rag_{book_name.strip()}", embeddings, allow_dangerous_deserialization=True)
    retriever = vectosstore.as_retriever()
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    chain = (
        {
            "context": retriever | format_docs,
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
    print(answer_from_book("Say about quantum mechanics", "a-brief-history-of-time"))