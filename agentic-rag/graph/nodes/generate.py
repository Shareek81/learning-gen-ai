from typing import Any, Dict
from graph.chains.generation import generation_chain
from graph.state import GraphState

def generate(state: GraphState) -> Dict[str, Any]:
    question = state["question"]
    documents = "\n".join(state["documents"])
    res = generation_chain.invoke({"context": documents, "question": question})
    return {"generation": res}
