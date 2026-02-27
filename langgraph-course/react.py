from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

load_dotenv()

@tool
def triple(number: float) -> float:
    """
    param number: a number to triple
    returns: the input number tripled
    """
    return float(number) * 3

# @tool
# def find_tokyo_weather() -> str:
#     """
#     params: none
#     returns: the weather of Tokyo
#     """
#     return "The weather in Tokyo is 31 degrees Celsius and sunny"

tools = [triple, TavilySearch(max_results=1)]

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0).bind_tools(tools)

