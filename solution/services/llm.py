
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.callbacks import BaseCallbackHandler

load_dotenv()


class TokenUsageCallback(BaseCallbackHandler):
    """Collect token usage across all LLM calls for one ticket."""

    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_calls = 0

    def on_llm_end(self, response, **kwargs):
        self.total_calls += 1

        usage = {}

        # Extract usage metadata from the LLM response.
        if response.llm_output:
            usage = response.llm_output.get(
                "token_usage",
                {}
            )

        # Fallback for providers exposing usage per generation.
        if not usage:
            for generation_list in response.generations:
                for generation in generation_list:
                    message = getattr(
                        generation,
                        "message",
                        None
                    )

                    if message:
                        usage = (
                            getattr(message, "usage_metadata", None)
                            or {}
                        )
                        if usage:
                            break

                if usage:
                    break

        if hasattr(usage, "model_dump"):
            usage = usage.model_dump()

        self.input_tokens += int(
            usage.get("prompt_tokens",
                      usage.get("input_tokens", 0))
        )

        self.output_tokens += int(
            usage.get("completion_tokens",
                      usage.get("output_tokens", 0))
        )


def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    if not model:
        raise ValueError("GROQ_MODEL is missing from .env")

    return ChatGroq(
        model=model,
        api_key=api_key,
        temperature=0,
        max_retries=2,
    )
