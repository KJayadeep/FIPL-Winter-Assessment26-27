import os
import time

from solution.graph.workflow import workflow
from solution.schemas.prediction import TicketPrediction
from solution.services.llm import TokenUsageCallback


# Groq standard synchronous API prices, USD per 1M tokens.
# Keep these configurable because provider prices can change.
MODEL_PRICING = {
    "openai/gpt-oss-20b": {
        "input": 0.17,
        "output": 0.36,
    },
    "openai/gpt-oss-120b": {
        "input": 0.33,
        "output": 0.71,
    },
}


def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = MODEL_PRICING.get(model)

    if pricing is None:
        raise ValueError(
            f"No pricing configured for model: {model}"
        )

    input_cost = input_tokens * pricing["input"] / 1_000_000
    output_cost = output_tokens * pricing["output"] / 1_000_000

    return round(input_cost + output_cost, 8)


def run_prediction(ticket: dict) -> dict:
    model = os.getenv("GROQ_MODEL", "unknown")
    callback = TokenUsageCallback()

    start_time = time.perf_counter()

    result = workflow.invoke(
        {"ticket": ticket},
        config={"callbacks": [callback]},
    )

    if os.getenv("PROFILE_WORKFLOW", "0") == "1":
        print("\n--- Node Execution Times ---")

        for node, elapsed in result.get(
            "node_timings", {}
        ).items():
            print(f"{node:15} {elapsed:10.2f} ms")

    latency_ms = (time.perf_counter() - start_time) * 1000

    prediction = result.get("prediction")

    if prediction is None:
        raise RuntimeError(
            f"Workflow did not generate a prediction for "
            f"{ticket.get('ticket_id', 'UNKNOWN')}"
        )

    cost_usd = calculate_cost(
        model,
        callback.input_tokens,
        callback.output_tokens,
    )

    # Replace placeholder telemetry with measured values.
    prediction["telemetry"] = {
        "latency_ms": round(latency_ms, 2),
        "input_tokens": callback.input_tokens,
        "output_tokens": callback.output_tokens,
        "cost_usd": cost_usd,
        "model": model,
    }

    validated = TicketPrediction.model_validate(prediction)

    return validated.model_dump()
