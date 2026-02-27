import asyncio
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from prevent_ssh_error import prevent_ssl_error

load_dotenv()
prevent_ssl_error()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# Resolve path to math server relative to this file (works from any cwd)
_MATH_SERVER = str(Path(__file__).resolve().parent / "servers" / "math_server.py")


async def main():
    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python",
                "args": [_MATH_SERVER],
                "transport": "stdio",
            },
            "weather": {
                "url": "http://127.0.0.1:8000/sse",
                "transport": "sse",
            }
        }
    )
    tools = await client.get_tools()
    agent = create_react_agent(llm, tools)
    # result = await agent.ainvoke({"messages": "What is 2 + 2?"})
    result = await agent.ainvoke(
        {"messages": HumanMessage("What is the sum and product of 30 and 11?")}
    )

    print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())