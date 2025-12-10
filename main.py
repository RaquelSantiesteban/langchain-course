from dotenv import load_dotenv
from langchain_classic import hub
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents.react.agent import create_react_agent
# not really an agent, it's a langchain chain, runnable
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

load_dotenv()


tool = [TavilySearch()]
# llm = ChatGoogleGenerativeAI(temperature=0, model="gemini-2.5-flash")
# llm = ChatOllama(temperature=0, model="gpt-oss:20b")
llm = ChatGroq(temperature=0, model="llama-3.3-70b-versatile")
# viene de langchain hub
react_prompt = hub.pull("hwchase17/react")
# crea un prompt template del repositorio especificado (hwchase)
agent = create_react_agent( #se llama agent pero no es agent, es simple chain
    llm=llm,
    tools=tool,
    prompt=react_prompt,
)

agent_executor = AgentExecutor(agent=agent, tools=tool, verbose=True)
chain = agent_executor

def main():
    print("Hello from langchain-course!")
    result = chain.invoke(
        input={
            # "input": "search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details"
            "input": "Search for 3 job postings for an AI engineer in the healthcare area in Spain for juniors or recent grad and lists their details."
        }
    )
    # result = llm.invoke("Search for 3 job postings for an AI engineer in the healthcare area in Spain for juniors or recent grad and lists their details.")
    print(result)

# el modelo parses out los strings de action y action input 
# (extraer, interpretar o descomponer el texto en sus componentes clave para realizar la acción solicitada)

# el scratchpad contiene todo el historial, todas las tools seleccionadas y los resultados de las tools

if __name__ == "__main__":
    main()
