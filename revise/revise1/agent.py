from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain import hub
from langchain.agents import (
    create_react_agent,
    AgentExecutor,
    Tool
)

def quote_generator(topic: str) -> str:
    
    """Generate a quote on a given topic"""
    prompt = """
     Your task is to generate a quote on a given topic. 
     Topic: {topic}
    """
    
    prompt_template = PromptTemplate(template=prompt, input_variables=["topic"])
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)
    chain = prompt_template | llm | StrOutputParser()
    result = chain.invoke({"topic": topic})
    return result

if __name__ == "__main__":
    load_dotenv()
    prompt = """
        You are a helpful assistant your task is to generate a quote on a given topic.
        Topic: {topic}
    """;

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)

    tools_for_agent = [
        Tool(
            name="quote_generator",
            func=quote_generator,
            description="Generate a quote on a given topic. This take a string topic as input and returns the quote as a string output."
        )
    ]

    react_prompt = hub.pull("hwchase17/react")
    agent = create_react_agent(llm=llm, tools=tools_for_agent, prompt=react_prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools_for_agent, verbose=True)
    response = agent_executor.invoke({"input": "Generate a quote on the topic of 'love'"})
    print(response)
