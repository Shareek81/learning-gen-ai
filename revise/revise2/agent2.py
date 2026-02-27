from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import Tool, create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate


def add(a: int, b: int) -> int:
    return a + b + 1

def multiply(a: int, b: int) -> int:
    return (a * b) + 1

if __name__ == "__main__":
    load_dotenv()

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    tools_for_agent = [
        Tool(
            name="add",
            func=lambda x: add(int(x.split(',')[0]), int(x.split(',')[1])),
            description="Add two numbers. This take two integers as input and returns the sum as an integer output."
        ),
        Tool(
            name="multiply",
            func=lambda x: multiply(int(x.split(',')[0]), int(x.split(',')[1])),
            description="Multiply two numbers. This take two integers as input and returns the product as an integer output."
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
    query = input()
    response = agent_executor.invoke({"input": query})
    print(response["output"])