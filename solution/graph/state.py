from typing import TypedDict, Any


class TicketState(TypedDict, total=False):

    # Original ticket
    ticket: dict

    # Ticket understanding
    problem_summary: str
    extracted_error_codes: list[str]
    user_intent: str

    # Classification
    module: str

    # Scope and clarity
    solvable_by_ai: bool
    solvability_reason: str
    solvability_confidence: float

    is_clear: bool
    missing_information: list[str]
    suggested_rewrite: str | None

    # Retrieval
    query: str
    retrieved_documents: list[dict]

    # Evidence evaluation
    evidence_sufficient: bool
    evidence_confidence: float
    citations: list[dict]
    similar_ticket_ids: list[str]

    # Solution generation
    requires_technical_team: bool
    solution: dict | None
    technical_solution: dict | None
    visibility: str

    # Final prediction
    prediction: dict

    # Routing
    next_step: str

    # Telemetry
    start_time: float
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str

    node_timings: dict[str, float]