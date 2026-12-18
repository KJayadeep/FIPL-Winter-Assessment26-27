
from copy import deepcopy


# Fields that are safe to expose as general ticket information.
PUBLIC_FIELDS = {
    "ticket_id",
    "solvable_by_ai",
    "clarity",
    "classification",
    "requires_technical_team",
    "visibility",
    "solution",
    "citations",
    "similar_ticket_ids",
    "confidence",
    "telemetry",
}


def get_visible_prediction(
    prediction: dict,
    role: str,
    user: str | None = None,
    assigned_to: str | None = None
) -> dict:

    allowed_roles = {
        "client",
        "support",
        "functional",
        "developer",
    }

    if role not in allowed_roles:
        raise ValueError("Invalid viewer role")

    # Explicit allowlist prevents accidental exposure of
    # newly introduced internal prediction fields.
    visible = {
        key: deepcopy(value)
        for key, value in prediction.items()
        if key in PUBLIC_FIELDS
    }

    requires_technical = prediction.get(
        "requires_technical_team", False
    )

    # Non-technical tickets follow the normal visibility rules.
    if not requires_technical:
        return visible

    # Technical escalation: clients receive only safe information.
    if role == "client":
        visible["technical_status"] = (
            "Escalated to technical team"
        )

        # Avoid exposing internal historical-ticket evidence.
        visible["citations"] = [
            citation
            for citation in visible.get("citations", [])
            if citation.get("source_type") == "module_note"
        ]

        visible["similar_ticket_ids"] = []
        return visible

    # Only the assigned developer can see the technical solution.
    if role == "developer":
        if (
            user is not None
            and assigned_to is not None
            and user == assigned_to
        ):
            visible["technical_solution"] = deepcopy(
                prediction.get("technical_solution")
            )
            return visible

    # Support, functional users and unassigned developers
    # receive a neutral escalation status, not the fix.
    visible["technical_status"] = (
        "Technical investigation required"
    )

    visible["technical_solution"] = None

    visible["citations"] = [
        citation
        for citation in visible.get("citations", [])
        if citation.get("source_type") == "module_note"
    ]

    visible["similar_ticket_ids"] = []

    return visible
