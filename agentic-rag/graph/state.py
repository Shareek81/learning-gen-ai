from typing import List, TypedDict

class GraphState(TypedDict):
    """
    Represent our Graph state
    """
    question: str
    generation: str
    web_search: bool
    documents: List[str]