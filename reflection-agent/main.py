from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from chains import generation_chain, reflection_chain
from preventssherror import prevent_ssl_error

load_dotenv()
prevent_ssl_error()

REFLECT = "reflect"
GENERATE = "generate"


class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def generation_node(state: MessageGraph):
    #print('Generation node called with messages:', state["messages"], end="\n\n")
    response = generation_chain.invoke({"messages": state["messages"]})
    return {"messages": [response]}


def reflection_node(state: MessageGraph):
    #print('Reflection node called with messages:', state["messages"], end="\n\n")
    response = reflection_chain.invoke({"messages": [HumanMessage(content=state["messages"][-1].content)]})
    #print(response)
    return {"messages": [HumanMessage(content=response.content)]}


def should_continue(state: MessageGraph) -> str:
    if len(state["messages"]) >= 3:
        return END
    return REFLECT


builder = StateGraph(MessageGraph)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)

builder.add_edge(START, GENERATE)
builder.add_conditional_edges(GENERATE, should_continue, {REFLECT: REFLECT, END: END})
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()

if __name__ == "__main__":
    response = graph.invoke(
        {
            "messages": [
                HumanMessage(content="Write a tweet about the latest tech trends")
            ]
        }
    )
    print(response["messages"][-1].content)
    
    # res = reflection_chain.invoke({"messages": [HumanMessage(content='"Get ready to level up! The latest tech trends are taking over the game! Artificial Intelligence is revolutionizing industries, 5G networks are paving the way for seamless connectivity, and Quantum Computing is solving complex problems like never before. What\'s your favorite trend? #TechTrends #Innovation"\n\nHow do you like it?')]})
    # print(res.content)