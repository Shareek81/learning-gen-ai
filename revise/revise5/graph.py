from dotenv import load_dotenv
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode
from tools import llm, tools
from langchain_core.messages import HumanMessage
from preventssherror import prevent_ssl_error

load_dotenv()
prevent_ssl_error()

workflow = StateGraph(MessagesState)

def llm_node(state: MessagesState):
    res = llm.invoke(state["messages"])
    return {"messages": [res]}

tool_node = ToolNode(tools)

workflow.add_node("llm", llm_node)
workflow.add_node("tool", tool_node)

workflow.add_edge(START, "llm")
workflow.add_edge("llm", "tool")
workflow.add_edge("tool", END)

app = workflow.compile()

if __name__ == "__main__":
    res = app.invoke({
        "messages": [
            HumanMessage(content="What is the sum of all the even numbers between 1 and 10?")
        ]
    })
    print(res["messages"])