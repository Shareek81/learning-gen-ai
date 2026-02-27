from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

@tool
def add_all_numbers(nums: list[int]) -> bool:
    """Adds all numnbers in a list and returns the sum."""
    print("---- ADD ALL NUMBERS ----")
    return sum(nums)
    

@tool
def add_even_numbers(nums: list[int]) -> bool:
    """Adds all even numbers in a list and returns the sum."""
    print("---- ADD EVEN NUMBERS ----")
    return sum(num for num in nums if num % 2 == 0)
    
tools = [add_all_numbers, add_even_numbers]

prompt_tamplate = ChatPromptTemplate.from_messages([
    SystemMessage(content="You are a helpful assistant that can perform mathematical operations on lists of numbers"),
    MessagesPlaceholder(variable_name="messages")
])
    
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0).bind_tools(tools)

chain = prompt_tamplate | llm