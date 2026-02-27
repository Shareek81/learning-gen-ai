from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

class CapitalAndPopulationOutputParser(BaseModel):
    capital: str = Field(description="The capital of the country")
    population: int = Field(description="The population of the country")



country_parser = PydanticOutputParser(pydantic_object=CapitalAndPopulationOutputParser)