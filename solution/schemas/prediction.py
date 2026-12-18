from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


ModuleName = Literal[
    "finance",
    "inventory",
    "sales",
    "procurement",
    "hr_payroll",
    "other",
]

Visibility = Literal[
    "direct",
    "technical_restricted",
    "manual",
]

Audience = Literal[
    "client",
    "functional",
    "support",
    "developer",
]


class Solvability(BaseModel):
    value: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(max_length=400)


class Clarity(BaseModel):
    is_clear: bool
    missing_information: list[str] = Field(
        default_factory=list
    )
    suggested_rewrite: str | None = None


class Classification(BaseModel):
    module: ModuleName


class Solution(BaseModel):
    summary: str
    steps: list[str] = Field(default_factory=list)
    audience: Audience


class Citation(BaseModel):
    source_type: Literal["ticket", "module_note"]
    id: str
    relevance: float = Field(ge=0.0, le=1.0)
    quote: str | None = Field(default=None, max_length=500)


class Telemetry(BaseModel):
    latency_ms: float = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    model: str


class TicketPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str

    solvable_by_ai: Solvability

    clarity: Clarity

    classification: Classification

    requires_technical_team: bool

    visibility: Visibility

    solution: Solution | None

    technical_solution: dict | None = None

    citations: list[Citation] = Field(
        default_factory=list
    )

    similar_ticket_ids: list[str] = Field(
        default_factory=list
    )

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    telemetry: Telemetry
