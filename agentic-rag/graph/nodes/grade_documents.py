from typing import Any, Dict

from langchain_classic.chains.hyde.prompts import web_search

from graph.chains.retrieval_grader import retrieval_grader
from graph.state import GraphState

def grade_documents(state: GraphState) -> Dict[str, Any]:
    print("grade_documents")
    document = state["documents"]
    question = state["question"]

    filtered_docs = []
    websearch = False

    for d in document:
        res = retrieval_grader.invoke(
            {"document": d, "question": question}
        )
        if res.binary_score == "yes":
            filtered_docs.append(d)
        else:
            websearch = True

    return {"documents": filtered_docs, "question": question, "web_search": websearch}