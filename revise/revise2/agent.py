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
import requests
from functools import wraps

def quote_generator(topic: str) -> str:
    
    """Generate a quote on a given topic"""
    prompt = """
     Your task is to generate a quote on a given topic. 
     Topic: {topic}
    """
    #print("Hello from tool");
    prompt_template = PromptTemplate(template=prompt, input_variables=["topic"])
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    chain = prompt_template | llm | StrOutputParser()
    result = chain.invoke({"topic": topic})
    return result

if __name__ == "__main__":

    # original_request = requests.Session.request

    # @wraps(original_request)
    # def new_request(self, method, url, **kwargs):
    #     if 'verify' not in kwargs:
    #         kwargs['verify'] = False
    #     return original_request(self, method, url, **kwargs)

    # requests.Session.request = new_request


    
    load_dotenv()
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    tools_for_agent = [
        Tool(
            name="quote_generator",
            func=quote_generator,
            description="Generate a quote on a given topic. This take a string topic as input and returns the quote as a string output."
        )
    ]

    react_prompt = """
        Answer the following questions as best you can. You have access to the following tools:

        {tools}

        Use the following format:

        Question: the input question you must answer
        Thought: you should always think about what to do
        Action: the action to take, should be one of [{tool_names}]
        Action Input: the input to the action
        Observation: the result of the action
        ... (this Thought/Action/Action Input/Observation can repeat N times)
        Thought: I now know the final answer
        Final Answer: the final answer to the original input question

        Begin!

        Question: {input}
        Thought:{agent_scratchpad}
    """
    react_prompt_template = PromptTemplate(template=react_prompt, input_variables=["input"])
    agent = create_react_agent(llm=llm, tools=tools_for_agent, prompt=react_prompt_template)
    agent_executor = AgentExecutor(agent=agent, tools=tools_for_agent, verbose=True)
    response = agent_executor.invoke({"input": "Software"})
    print(response["output"])
