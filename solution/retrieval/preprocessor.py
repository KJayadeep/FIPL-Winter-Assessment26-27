from langchain_core.documents import Document


def ticket_to_document(ticket: dict) -> Document:
    """Convert one historical ticket into a searchable document."""

    ticket_id = ticket["ticket_id"]

    steps = ticket.get("resolution_steps") or []
    error_codes = ticket.get("error_codes") or []
    config_keys = ticket.get("config_keys") or []

    content = f"""
Ticket ID: {ticket_id}

Subject:
{ticket.get("subject", "")}

Problem:
{ticket.get("description", "")}

Attachment information:
{ticket.get("attachments_text") or "None"}

Root cause:
{ticket.get("root_cause") or "Not documented"}

Previous solution:
{ticket.get("solution") or "Not documented"}

Resolution steps:
{" ".join(steps)}

Error codes:
{" ".join(error_codes)}

Configuration keys:
{" ".join(config_keys)}
"""

    metadata = {
        "source_id": ticket_id,
        "source_type": "ticket",
        "module": ticket.get("module") or "unknown",
        "resolved_by_role": ticket.get("resolved_by_role") or "unknown",
    }

    return Document(
        page_content=content.strip(),
        metadata=metadata
    )


def module_to_document(note: dict) -> Document:
    """Convert a module note into a searchable document."""

    filename = note["filename"]
    module = filename.removesuffix(".txt")

    return Document(
        page_content=note["content"],
        metadata={
            "source_id": note["id"],
            "source_type": "module_note",
            "module": module
        }
    )


def create_documents(
    tickets: list[dict],
    notes: list[dict]
) -> list[Document]:
    """Convert all source records into LangChain Documents."""

    documents = []

    for ticket in tickets:
        documents.append(ticket_to_document(ticket))

    for note in notes:
        documents.append(module_to_document(note))

    return documents
