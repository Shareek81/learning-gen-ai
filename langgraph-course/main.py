from dotenv import load_dotenv
import os
from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, StateGraph, START, END
from nodes import run_agent_reasoning, tool_node
from preventssherror import prevent_ssl_error

load_dotenv()
prevent_ssl_error()

AGENT_REASON = "agent_reason"
ACT = "act"
LAST = -1

def should_continue(state: MessagesState) -> str:
    """
    Check if the agent should continue reasoning.
    """
    if state["messages"][LAST].tool_calls:
        return ACT
    return END

flow = StateGraph(MessagesState)

flow.add_node(AGENT_REASON, run_agent_reasoning)
flow.add_node(ACT, tool_node)

flow.add_edge(START, AGENT_REASON)
flow.add_conditional_edges(AGENT_REASON, should_continue, {ACT: ACT, END: END})
flow.add_edge(ACT, AGENT_REASON)

app = flow.compile()
#app.get_graph().draw_mermaid_png(output_file_path="flow.png")

if __name__ == "__main__":
    print("React agent with function calling in LangGraph")
    res = app.invoke({"messages": [HumanMessage(content="What is the weather in Tokyo? List it and then triple the temperature")]})
    #print(res)
    print(res["messages"][LAST].content[0]["text"])