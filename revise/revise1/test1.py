from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate


if __name__ == "__main__":
    load_dotenv()
    prompt = """
        What is the capital of {statename}?
    """
    prompt_template = PromptTemplate(template=prompt, input_variables=["statename"])

    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    chain =(
            {
                "statename": RunnablePassthrough()
            } 
            | prompt_template 
            | model 
            | StrOutputParser()
    )

    res = chain.invoke("Tamil Nadu")
    print(res)