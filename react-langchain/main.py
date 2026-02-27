from tempfile import template
from typing import Union, List

from click import prompt
from dotenv import load_dotenv
from langchain.agents import tool
from langchain.agents.format_scratchpad import format_log_to_str
from langchain.agents.output_parsers import ReActSingleInputOutputParser
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.prompts import PromptTemplate
from langchain.tools import Tool
from langchain_core.tools import render_text_description
from langchain_google_genai import ChatGoogleGenerativeAI
from callbacks import AgentCallbackHandler

load_dotenv()


@tool
def get_text_length(text: str) -> int:
    """Returns the number of characters in a string."""
    # print(f"getting text length: {text}")
    text = text.strip("'\n").strip('"')
    return len(text)

def get_tool_by_name(tools_available: List[Tool], name: str) -> Tool:
    for t in tools_available:
        if t.name == name:
            return t
    return ValueError

if __name__ == "__main__":
    tools = [get_text_length]

    template = """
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
        Thought: {agent_scratchpad}
    """

    prompt = PromptTemplate.from_template(template=template).partial(
        tools=render_text_description(tools), tool_names=", ".join([t.name for t in tools])
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0,
        callbacks=[AgentCallbackHandler()]
    )
    intermediate_steps = []

    agent = {"input": lambda x:x["input"], "agent_scratchpad": lambda x:format_log_to_str(x["agent_scratchpad"])} | prompt | llm
    agent_step = ""

    while not isinstance(agent_step, AgentFinish):
        agent_step: Union[AgentAction, AgentFinish] = ReActSingleInputOutputParser().parse(agent.invoke({"input": "What is the length of 'DOG' in characters", "agent_scratchpad": intermediate_steps}).content.split("Observation:")[0])

        print(agent_step)
        if isinstance(agent_step, AgentAction):
            tool_name = agent_step.tool
            tool_input = agent_step.tool_input
            tool_to_use = get_tool_by_name(tools, tool_name)

            observation = tool_to_use.func(str(tool_input))
            #print(observation)
            intermediate_steps.append((agent_step, str(observation)))
            print("Intermediate steps:", format_log_to_str(intermediate_steps))

    # agent_step: Union[AgentAction, AgentFinish] = ReActSingleInputOutputParser().parse(agent.invoke(
    #     {"input": "What is the length of 'DOG' in characters", "agent_scratchpad": intermediate_steps}).content)
    # print(agent_step)
    if isinstance(agent_step, AgentFinish):
        print(agent_step.return_values)
