from typing import Any, Dict
from graph.state import GraphState
from ingestion import retriever

def retrieve(state: GraphState) -> Dict[str, Any]:
    print("Retrieving...")
    question = state["question"]
    documents = retriever.invoke(question)
    documents_str = [d.page_content for d in documents]
    return {"documents": documents_str, "question": question}