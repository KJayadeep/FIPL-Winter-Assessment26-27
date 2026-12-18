import json
from pathlib import Path


def load_past_tickets(file_path: str) -> list[dict]:
    """Load historical support tickets from JSON."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Ticket file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        tickets = json.load(file)

    if not isinstance(tickets, list):
        raise ValueError("Expected past tickets JSON to contain a list")

    return tickets


def load_module_notes(directory: str) -> list[dict]:
    """Load all ERP module notes."""

    module_dir = Path(directory)

    if not module_dir.exists():
        raise FileNotFoundError(f"Module directory not found: {module_dir}")

    module_ids = {
        "finance.txt": "MOD-FINANCE",
        "inventory.txt": "MOD-INVENTORY",
        "sales.txt": "MOD-SALES",
        "procurement.txt": "MOD-PROCUREMENT",
        "hr_payroll.txt": "MOD-HR_PAYROLL",
    }

    notes = []

    for filename, source_id in module_ids.items():
        file_path = module_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(f"Missing module note: {file_path}")

        content = file_path.read_text(encoding="utf-8")

        notes.append({
            "id": source_id,
            "filename": filename,
            "content": content
        })

    return notes
