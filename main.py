from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool, render_text_description, tool
from langchain_classic.tools import tool
from langchain_groq import ChatGroq
from langchain_core.agents import AgentAction, AgentFinish
from typing import List, Union
from langchain_classic.agents.output_parsers import ReActSingleInputOutputParser
from langchain_classic.agents.format_scratchpad import format_log_to_str

from callbacks import AgentCallbackHandler

load_dotenv()


@tool
def get_text_length(text: str) -> int:
    """Returns the lenght of a text by characters"""
    print(f"get_text_length enter with {text=}")
    text = text.strip("'\n").strip(
        '"'
    )  # stripping away non alphabetic characters just in case
    return len(text)


def find_tool_by_name(tools: List[Tool], tool_name: str) -> Tool:
    for tool in tools:
        if tool.name == tool_name:
            return tool
    raise ValueError(f"Tool wtih name {tool_name} not found")


if __name__ == "__main__":
    print("Hello ReAct")
    tools = [get_text_length]
    # the tool selection happens from this propmt:
    template = """
    Answer the following questions as best you can. You have access to the following tools:

    {tools}

    Use the following format:

    Question: the input question you must answer
    Thought: you should always think about what to do
    Action: the action to take, should be one of [{tool_names}]
    Action Input: the input to the action
    Observation: the result of the action
    ... (this Thought/Action/Action Input/Observation can repeat N times)
    Thought: I now know the final answer
    Final Answer: the final answer to the original input question

    Begin!

    Question: {input}
    Thought: {agent_scratchpad}
    """
    # agent_scratchpad contains all the history so the llm does not repeat steps

    prompt = PromptTemplate.from_template(template=template).partial(
        tools=render_text_description(tools),
        tool_names=", ".join([t.name for t in tools]),
    )
    # llms receive only text as input,
    # so the tool list must be transformed into a string with the descriptions

    llm = ChatGroq(
        temperature=0,
        model="llama-3.3-70b-versatile",
        callbacks=[AgentCallbackHandler()],
        stop=[
            "\nObservation",
            "Observation:",
            "\nObservation:",
        ],
    )
    # stops generating after the Observation token
    intermediate_steps = []  # to keep track of the history

    agent = (
        {
            "input": lambda x: x["input"],
            "agent_scratchpad": lambda x: format_log_to_str(x["agent_scratchpad"]),
        }
        # format_log_to_str: transformar los pydantics en str para que el llm pueda entenderlo
        | prompt
        | llm
        | ReActSingleInputOutputParser()
    )
    # ReActSingleInputOutputParser expects the output to be in one of two formats:
    # 1: Action, Action Input
    # 2:

    agent_step = ""
    while not isinstance(agent_step, AgentFinish):
        # agent_step puede ser o de clase AgentAction, o de clase AgentFinish
        # AgentAction tiene la infor para runnear la tool y darnos la observation (result of the tool)
        agent_step: Union[AgentAction, AgentFinish] = agent.invoke(
            {
                "input": "What is the length in characters of the text DOG?",
                "agent_scratchpad": intermediate_steps,
            }
        )
        print(agent_step)

        if isinstance(agent_step, AgentAction):
            # si es de clase agentaction, se coge el nombre de la tool, se busca, y se runnea
            tool_name = agent_step.tool
            tool_to_use = find_tool_by_name(tools, tool_name)
            tool_input = agent_step.tool_input
            observation = tool_to_use.func(str(tool_input))
            print(f"{observation=}")
            intermediate_steps.append(
                (agent_step, str(observation))
            )  # para guardar la history del step en cada iteración

    if isinstance(agent_step, AgentFinish):
        print(agent_step.return_values)
