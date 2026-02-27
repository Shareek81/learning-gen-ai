from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from preventssherror import prevent_ssl_error
from langchain_core.tools import StructuredTool
from langgraph.prebuilt import ToolNode
from schemas import AnswerQuestion, ReviseAnswer

load_dotenv()
prevent_ssl_error()

tavily_tool = TavilySearch(max_results=3)

def run_queries(search_queries: list[str], **kwargs):
    """Run search queries and return the results."""
    return tavily_tool.batch([{"query": query} for query in search_queries])


executor_tool = ToolNode([
    StructuredTool.from_function(run_queries, name=AnswerQuestion.__name__),
    StructuredTool.from_function(run_queries, name=ReviseAnswer.__name__)
])
