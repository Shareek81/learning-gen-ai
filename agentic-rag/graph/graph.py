from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

from preventssherror import prevent_ssl_error
from graph.consts import RETRIEVE, GENERATE, GRADE_DOCUMENTS, WEB_SEARCH
from graph.nodes import retrieve, grade_documents, web_search, generate
from graph.state import GraphState
from graph.chains.hallucination_grader import  hallucination_grader
from graph.chains.answer_grader import answer_grader
from graph.chains.router import question_router

load_dotenv()
prevent_ssl_error()

def decide_to_generate(state: GraphState):
    if state["web_search"]:
        return WEB_SEARCH
    return GENERATE

def decide_if_answer_valid(state: GraphState):
    print("----CHECK HALLUCINATION----")
    generation = state["generation"]
    documents = state["documents"]
    question = state["question"]
    res = hallucination_grader.invoke({
        "documents": documents,
        "generation": generation
    })
    if res.binary_score:
        print("----ANSWER IS GROUNDED----")
        print("----CHECK ANSWER ANSWERS THE QUESTION----")
        answers = answer_grader.invoke({
            "question": question,
            "generation": generation
        })
        if answers.binary_score:
            print("----ANSWER ANSWERS THE QUESTION----")
            return "useful"
        else:
            print("----ANSWER DOES NOT ANSWER THE QUESTION----")
            return "not useful"
    else:
        print("----ANSWER IS NOT GROUNDED----")
        return "not grounded"


def identify_data_source(state: GraphState):
    question = state["question"]
    res = question_router.invoke({
        "question": question,
    })
    return res.datasource


workflow = StateGraph(GraphState)

workflow.add_node(RETRIEVE, retrieve)
workflow.add_node(GRADE_DOCUMENTS, grade_documents)
workflow.add_node(WEB_SEARCH, web_search)
workflow.add_node(GENERATE, generate)

workflow.set_conditional_entry_point(identify_data_source, {
    "vectorstore": RETRIEVE,
    "websearch": WEB_SEARCH
})
workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)
workflow.add_conditional_edges(GRADE_DOCUMENTS, decide_to_generate, {GENERATE: GENERATE, WEB_SEARCH: WEB_SEARCH})
workflow.add_edge(WEB_SEARCH, GENERATE)
workflow.add_conditional_edges(GENERATE, decide_if_answer_valid, {
    "not useful": WEB_SEARCH,
    "useful": END,
    "not grounded": GENERATE
})

app = workflow.compile()
app.get_graph().draw_mermaid_png(output_file_path="flow.png")





