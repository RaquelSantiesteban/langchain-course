from typing import Dict, List, Any
from langchain_classic.callbacks.base import BaseCallbackHandler
from langchain_classic.schema import LLMResult


class AgentCallbackHandler(BaseCallbackHandler):  # hereda de BaseCallbackHandler
    def on_llm_start(
        self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any
    ) -> Any:
        """Run when LLM starts running."""
        print(
            f"***Prompt to LLM was:***\n{prompts[0]}"
        )  # para ver cual es el propmt del LLM
        print("*********")

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> Any:
        """Run when LLM ends running."""
        """Run when LLM ends running."""
        print(
            f"***LLM Response:***\n{response.generations[0][0].text}"
        )  # para ver cual es la respuesta
        print("*********")
