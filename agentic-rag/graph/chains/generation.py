import langchainhub
from langchain_classic.chains.summarize.refine_prompts import prompt_template
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from preventssherror import prevent_ssl_error

load_dotenv()
prevent_ssl_error()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)
prompt = PromptTemplate.from_template("""
You are an answering assistant who answer question based on the context given
context: {context}
question: {question}
""")

generation_chain = prompt | llm | StrOutputParser()
