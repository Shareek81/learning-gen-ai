from dotenv import load_dotenv
from langchain import hub
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import Tool, create_react_agent, AgentExecutor
from langchain_experimental.tools import PythonREPLTool
from preventssherror import prevent_ssl_error
from langchain_experimental.agents.agent_toolkits import create_csv_agent


load_dotenv()
prevent_ssl_error()


def main():
    print("Start...")

    instructions = """
        You are an agent designed to write and execute python code to answer questions.
        You have access to a python REPL, which you can use to execute python code.
        If you get an error, debug your code and try again.
        Only use the output of your code to answer the question. 
        You might know the answer without running any code, but you should still run the code to get the answer.
        If it does not seem like you can write code to answer the question, just return "I don't know" as the answer.
    """

    base_prompt = hub.pull("langchain-ai/react-agent-template")
    prompt = base_prompt.partial(instructions = instructions)

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    tools = [PythonREPLTool()]

    agent = create_react_agent(
        prompt=prompt,
        llm=llm,
        tools=tools
    )

    python_agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True
    )

    # agent_executor.invoke(
    #     input={
    #         "input": """generate and save 5 QRcodes
    #                     that point to www.udemy.com/course/langchain, you have the qrcode package installed already
    #                     It should create a directory named qrcode if not exist and place the qr code inside that"""
    #     }
    # )

    csv_agent_executor = create_csv_agent(
        llm=llm,
        path="episode_info.csv",
        verbose=True,
        allow_dangerous_code=True
    )

    # csv_agent.invoke(
    #     input={"input": "how many columns are there in file episode_info.csv"}
    # )


    ####### Router Agent #######
    tools = [
        Tool(
            name="Python Agent",
            func=lambda x: python_agent_executor.invoke({"input": x}),
            description="""useful when you need to transform natural language to python and execute the python code,
                              returning the results of the code execution
                              DOES NOT ACCEPT CODE AS INPUT""",
        ),
        Tool(
            name="CSV Agent",
            func=lambda x: csv_agent_executor.invoke({"input": x}),
            description="""useful when you need to answer question over episode_info.csv file,
                             takes an input the entire question and returns the answer after running pandas calculations""",
        ),
    ]
    prompt1 = base_prompt.partial(instructions = '')
    grand_agent = create_react_agent(
        prompt=prompt1,
        llm = llm,
        tools= tools
    )
    grand_agent_executor = AgentExecutor(agent = grand_agent, tools=tools, verbose=True)
    print(
        grand_agent_executor.invoke(
            {"input": "Which season has the most episodes ?"}
        )
    )

    # print(
    #     grand_agent_executor.invoke(
    #         {
    #             "input": "Generate and save in current working directory 15 qrcodes that point to `www.udemy.com/course/langchain`",
    #         }
    #     )
    # )

if __name__ == "__main__":
    #print(PythonREPLTool().name)
    main()
