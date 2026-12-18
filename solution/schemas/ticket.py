from pydantic import BaseModel, Field, ConfigDict


class TicketInput(BaseModel):
    model_config = ConfigDict(extra="allow")

    ticket_id: str
    subject: str = ""
    description: str = ""

    client_id: str | None = None
    priority: str | None = None
    created_at: str | None = None

    attachments_text: str | None = None
    error_codes: list[str] = Field(default_factory=list)
    config_keys: list[str] = Field(default_factory=list)
