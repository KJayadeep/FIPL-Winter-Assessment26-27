from solution.schemas.prediction import TicketPrediction


def build_prediction(state: dict) -> dict:
    ticket = state.get("ticket", {})

    solvable = state.get("solvable_by_ai", False)
    if isinstance(solvable, dict):
        solvable = solvable.get("value", False)

    prediction_data = {
        "ticket_id": ticket.get("ticket_id", "UNKNOWN"),

        "solvable_by_ai": {
            "value": bool(solvable),
            "confidence": state.get(
                "solvability_confidence", 0.0
            ),
            "reason": state.get(
                "solvability_reason", ""
            )[:400],
        },

        "clarity": {
            "is_clear": state.get("is_clear", False),
            "missing_information": state.get(
                "missing_information", []
            ),
            "suggested_rewrite": state.get(
                "suggested_rewrite"
            ),
        },

        "classification": {
            "module": state.get("module", "other")
        },

        "requires_technical_team": state.get(
            "requires_technical_team", False
        ),

        "visibility": state.get("visibility", "manual"),

        "solution": state.get("solution"),

        "technical_solution": state.get(
            "technical_solution"
        ),

        "citations": state.get("citations", []),

        "similar_ticket_ids": state.get(
            "similar_ticket_ids", []
        ),

        "confidence": state.get(
            "evidence_confidence", 0.0
        ),

        "telemetry": {
            "latency_ms": state.get("latency_ms", 0),
            "input_tokens": state.get("input_tokens", 0),
            "output_tokens": state.get("output_tokens", 0),
            "cost_usd": state.get("cost_usd", 0.0),
            "model": state.get("model", "unknown"),
        },
    }

    validated_prediction = TicketPrediction.model_validate(
        prediction_data
    )

    return {
        "prediction": validated_prediction.model_dump()
    }
