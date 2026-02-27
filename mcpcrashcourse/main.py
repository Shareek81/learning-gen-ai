from typing import Dict, Any
from dotenv import load_dotenv
from prevent_ssh_error import prevent_ssl_error
from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import ToolNode
import asyncio
from pathlib import Path
from langchain_core.messages import HumanMessage, SystemMessage


load_dotenv()
prevent_ssl_error()


_MATH_SERVER = str(Path(__file__).resolve().parent / "servers" / "math_server.py")
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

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

workflow = StateGraph(MessagesState)

# Make this async
async def react_node(state: Dict[str, Any]) -> Dict[str, Any]:
    tools = await client.get_tools()
    llm_with_tools = llm.bind_tools(tools)
    res = await llm_with_tools.ainvoke([
        SystemMessage(content="You are a helpful assistant, you output the tool call or the answer. If no tool call is required just provide a readable output"), 
        *state["messages"]
    ])
    return {"messages": [res]}

# Make this async
async def tools_node(state: Dict[str, Any]) -> Dict[str, Any]:
    tools = await client.get_tools()
    tool_node = ToolNode(tools)
    # Use ainvoke for async execution
    result = await tool_node.ainvoke(state)
    return result

async def should_call_tool(state: Dict[str, Any]) -> bool:
    last_message = state["messages"][-1]
    return hasattr(last_message, 'tool_calls') and last_message.tool_calls is not None and len(last_message.tool_calls) > 0

workflow.add_node("react", react_node)
workflow.add_node("tools", tools_node)

workflow.add_edge(START, "react")
workflow.add_conditional_edges("react", should_call_tool, {
    True: "tools",
    False: END,
})
workflow.add_edge("tools", "react")

app = workflow.compile()


async def main():
    result = await app.ainvoke({"messages": [HumanMessage("What is the sum of 30 and 11?")]})
    print(result["messages"][-1])


if __name__ == "__main__":
    asyncio.run(main())