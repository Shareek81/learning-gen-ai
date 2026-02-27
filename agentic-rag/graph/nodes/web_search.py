from typing import Any, Dict
from langchain_tavily import TavilySearch
from langchain_core.documents import Document
from graph.state import GraphState
from dotenv import load_dotenv
from preventssherror import prevent_ssl_error

load_dotenv()
prevent_ssl_error()


web_search_tool = TavilySearch(max_result=3)

def web_search(state: GraphState) -> Dict[str, Any]:
    print("------WEB SEARCH------")
    question = state["question"]
    documents = state.get("documents")
    tavily_search = web_search_tool.invoke({"query": question})
    if documents is None:
        documents = []
    for d in tavily_search["results"]:
        documents.append(d["content"])
    return {"documents": documents, "question": question}


if __name__ == "__main__":
    web_search(state={"question":"agent memory", "documents":None})
