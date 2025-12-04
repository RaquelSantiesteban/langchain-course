from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_tavily import TavilySearch
from tavily import TavilyClient

from typing import List
from pydantic import BaseModel, Field

load_dotenv()
tavily = TavilyClient()


class Source(BaseModel):
    """Schema for a source used by the agent"""
    url:str = Field(description="The URL of the source")
    
    
class AgentResponse(BaseModel):
    """Schema for agent response with answer and source"""
    answer:str = Field(description="The agent's answer to the query")
    sources:List[Source] = Field(default_factory=list, description="List pf spurces used to generate the answer")

@tool
def search(query: str) -> str:
    """
    This is a tool that searches over the internet
    Args:
        query: the query to search for
    Returns: 
        The search result
    """
    print(f'Searching for {query}')
    return tavily.search(query=query)


llm = ChatGoogleGenerativeAI(temperature=0, model="gemini-2.5-flash")
tools = [search]
# tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

def main():
    print("Hello from langchain-course!")
    #result = agent.invoke({"messages": HumanMessage(content="What is the weather in Tokyo")})
    result = agent.invoke({"messages": HumanMessage(content="Search for 3 job postings for an AI engineer in the healthcare area in Spain for juniors or recent grad and lists their details.")})
    print(result)

# HumanMessage: input
# AIMessage: AI decision to call the search tool and with which arguments
# Langchain went and executed that tool
# ToolMessage: result of the tool
# Langchain went and made another LLM call withh input, decision to call tool and result of the tool
# AIMessage: final result
# The final LLM call did not choose to call a tool cause it had all the info it needed


if __name__ == "__main__":
    main()
