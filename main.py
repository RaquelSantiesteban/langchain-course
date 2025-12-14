from dotenv import load_dotenv
from langchain_classic import hub
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents.react.agent import \
    create_react_agent  # not really an agent, it's a langchain chain, runnable
# from langchain_core.output_parsers.pydantic import \
#     PydanticOutputParser  # takes de llm response ans transforms it into Pydantic object
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import \
    RunnableLambda  # wrapper that turns functions into a runnable,
# # from langchain_google_genai import ChatGoogleGenerativeAI
# # from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

from prompt import REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS
from schemas import AgentResponse

#an object that implements the langchain runnable interface (turns everything into invocable)



load_dotenv()


tool = [TavilySearch()]
# llm = ChatGoogleGenerativeAI(temperature=0, model="gemini-2.5-flash")
# llm = ChatOllama(temperature=0, model="gpt-oss:20b")
llm = ChatGroq(temperature=0, model="llama-3.3-70b-versatile")
# viene de langchain hub
structured_llm = llm.with_structured_output(AgentResponse) # more reliable
# Creates new instance of the model configured to produce output in structured format
react_prompt = hub.pull("hwchase17/react")
# crea un prompt template del repositorio especificado (hwchase)

# output_parser = PydanticOutputParser(pydantic_object=AgentResponse)
react_prompt_with_format_instructions = PromptTemplate(
    template=REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS,
    input_variables=["input", "agent_schratchpad", "tool_names"]
).partial(format_instructions="") #output_parser.get_format_instructions()) # para variables que salen luego en el workflow

agent = create_react_agent(  # se llama agent pero no es agent, es simple chain
    llm=llm,
    tools=tool,
    # prompt=react_prompt,
    prompt=react_prompt_with_format_instructions,
)

agent_executor = AgentExecutor(agent=agent, tools=tool, verbose=True)
extract_output = RunnableLambda(lambda x: x["output"])
#busca el output key en el diccionario (el input)
# parse_output = RunnableLambda(lambda x: output_parser.parse(x))
#el input es el output de extract_output

chain = agent_executor | extract_output | structured_llm #parse_output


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
