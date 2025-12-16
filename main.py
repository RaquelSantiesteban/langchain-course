from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

from schemas import AgentResponse

tools = [TavilySearch()]
llm = ChatGroq(model="llama-3.3-70b-versatile")


agent = create_agent(
    model=llm,
    tools=tools,
    response_format=AgentResponse,
)


def main():
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Search for 3 job postings for an AI engineer in the healthcare area in Spain for juniors or recent grad and lists their details",
                }
            ]
        }
    )
    # Access structured response from the agent
    print(result["structured_response"])


if __name__ == "__main__":
    main()

