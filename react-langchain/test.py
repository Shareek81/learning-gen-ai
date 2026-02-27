from langchain.agents.output_parsers import ReActSingleInputOutputParser

res = (ReActSingleInputOutputParser()
       .parse("""
            Thought: I now know the final answer
            Final Answer: johndoe_1712"""))

print(res.return_values)