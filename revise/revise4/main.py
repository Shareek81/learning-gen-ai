from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from preventssherror import prevent_ssl_error
from tools.booklist import get_booklist
from langchain.agents import Tool, create_react_agent, AgentExecutor
from langchain import hub
from tools.find_book import find_book
from tools.answer_from_book import answer_from_book
import os


def do_action(user_query: str):
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)

    tools_for_agent = [
        Tool(
            name="book_list",
            func=lambda x: get_booklist(),
            description="Get the list of books available. This take a no input and returns the list of books separated by commas as a string output."
        ),
        Tool(
            name="find_book",
            func=lambda x: find_book(x),
            description="Find a book based on a query. This takes a query as input and returns the name of the book as a string output."
        ),
        Tool(
            name="book_answering_tool",
            func=lambda x: answer_from_book(x.split(',')[0], x.split(',')[1]),
            description="Answer a question from a book. The input look like 'question, book_name' and returns the answer as a string output."
        )
    ]
   
    react_prompt = hub.pull("langchain-ai/react-agent-template")
    custom_react_prompt = react_prompt.partial(
        instructions = """
            Final answer should include the name of the book and the answer.
            Format:
            Book: <book_name>
            <answer for the question>
            Example:
            Book: A Brief History of Time
            A Brief History of Time is a popular science book in which Stephen Hawking explains complex concepts of cosmology in a way that non-scientists can understand.
        """
    )
    agent = create_react_agent(llm=model, tools=tools_for_agent, prompt=custom_react_prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools_for_agent, verbose=True)
    response = agent_executor.invoke({"input": user_query})
    return response

if __name__ == "__main__":
    load_dotenv()
    #print(os.environ.get("GOOGLE_API_KEY"))
    prevent_ssl_error()
    user_query = input("Enter your query: ")
    response = do_action(user_query)
    print(response["output"])
