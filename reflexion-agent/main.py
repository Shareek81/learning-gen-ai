from dotenv import load_dotenv
from typing import Literal
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from chains import first_responder_chain, revisor
from tool_executor import executor_tool
from chains import parser_pydantic_revise

load_dotenv()
MAX_ITERATIONS = 1

def draft_node(state: MessagesState):
    response = first_responder_chain.invoke({"messages": state["messages"]})
    return {"messages": [response]}

def revise_node(state: MessagesState):
    response = revisor.invoke({"messages": state["messages"]})
    return {"messages": [response]}

def event_loop(state: MessagesState) -> Literal["execute_tools", END]:
    count_tool_visits = sum(
        1 if isinstance(item, ToolMessage) else 0 for item in state["messages"]
    )
    if count_tool_visits > MAX_ITERATIONS:
        return END
    else:
        return "execute_tools"

builder = StateGraph(MessagesState)
builder.add_node("draft", draft_node)
builder.add_node("revise", revise_node)
builder.add_node("execute_tools", executor_tool)
builder.add_edge(START, "draft")
#builder.add_edge("draft", END)
builder.add_edge("draft", "execute_tools")
builder.add_edge("execute_tools", "revise")
builder.add_conditional_edges(
    "revise",
    event_loop,
    {
        "execute_tools": "execute_tools",
        END: END
    }
)
graph = builder.compile()
print(graph.get_graph().draw_mermaid())

if __name__ == "__main__":
    res = graph.invoke(
        {
            "messages": [
                HumanMessage(content="Write about Quantum Computing and when it will be in practical use, what a engineer should start learning")
            ]
        }
    )
    last_message = parser_pydantic_revise.invoke(res["messages"][-1])
    print(last_message)
    #print(last_message.tool_calls[0]["args"]["answer"])