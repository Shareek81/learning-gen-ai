from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from output_parsers import country_parser
from langchain_core.prompts import PromptTemplate




if __name__ == "__main__":
    load_dotenv()

    prompt = "What is the capital and population of India? Format: {format_instructions}"
    prompt_template = PromptTemplate(template=prompt, partial_variables={"format_instructions": country_parser.get_format_instructions()})
    #print(prompt_template.format())
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    chain = prompt_template | model | country_parser
    response = chain.invoke(input={})
    print(response.capital)
    print(response.population)
