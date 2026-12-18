import argparse
import json
import os
import sys
import time
from pathlib import Path

from solution.retrieval.indexer import build_indexes
from solution.schemas.prediction import TicketPrediction
from solution.security.access_control import get_visible_prediction
from solution.services.prediction_runner import run_prediction


VALID_MODULES = {
    "finance",
    "inventory",
    "sales",
    "procurement",
    "hr_payroll",
    "other",
}


def fallback_prediction(
    ticket: dict,
    latency_ms: float = 0.0,
) -> dict:
    """Return a safe manual-review prediction when processing fails."""

    ticket_id = (
        ticket.get("ticket_id", "UNKNOWN")
        if isinstance(ticket, dict)
        else "UNKNOWN"
    )

    module = (
        ticket.get("module")
        if isinstance(ticket, dict)
        else None
    )
    if module not in VALID_MODULES:
        module = "other"

    prediction = {
        "ticket_id": str(ticket_id),
        "solvable_by_ai": {
            "value": False,
            "confidence": 0.0,
            "reason": "Automatic processing failed; manual review is required.",
        },
        "clarity": {
            "is_clear": False,
            "missing_information": [],
            "suggested_rewrite": None,
        },
        "classification": {"module": module},
        "requires_technical_team": False,
        "visibility": "manual",
        "solution": None,
        "technical_solution": None,
        "citations": [],
        "similar_ticket_ids": [],
        "confidence": 0.0,
        "telemetry": {
            "latency_ms": max(0.0, latency_ms),
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "model": os.getenv("GROQ_MODEL", "unknown"),
        },
    }

    return TicketPrediction.model_validate(prediction).model_dump()


def predict_safely(ticket: dict) -> dict:
    """Run one prediction and preserve the ticket if processing fails."""

    start = time.perf_counter()

    try:
        return run_prediction(ticket)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        ticket_id = (
            ticket.get("ticket_id", "UNKNOWN")
            if isinstance(ticket, dict)
            else "UNKNOWN"
        )
        print(
            f"Warning: prediction failed for {ticket_id}: {exc}",
            file=sys.stderr,
        )
        return fallback_prediction(ticket, elapsed_ms)


def read_jsonl(path: str):
    """Yield one JSON object per non-empty JSONL line."""

    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("Each JSONL record must be an object")
                yield record
            except Exception as exc:
                print(
                    f"Warning: invalid JSON on line {line_number}: {exc}",
                    file=sys.stderr,
                )
                yield {
                    "ticket_id": f"INVALID-LINE-{line_number}",
                    "_input_error": True,
                }


def command_index(args):
    build_indexes(
        tickets_path=args.tickets,
        modules_path=args.modules,
    )
    print("Indexing completed.")


def command_predict(args):
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    processed = 0

    with output_path.open("w", encoding="utf-8") as output_file:
        for ticket in read_jsonl(str(input_path)):
            if ticket.pop("_input_error", False):
                prediction = fallback_prediction(ticket)
            else:
                prediction = predict_safely(ticket)

            output_file.write(
                json.dumps(prediction, ensure_ascii=False) + "\n"
            )
            output_file.flush()
            processed += 1
            print(
                f"[{processed}] Processed ticket: "
                f"{prediction['ticket_id']}"
            )

    print(f"Completed: {processed} predictions written to {output_path}")


def f1_score(gold_positive: list[bool], predicted_positive: list[bool]) -> float:
    tp = sum(g and p for g, p in zip(gold_positive, predicted_positive))
    fp = sum((not g) and p for g, p in zip(gold_positive, predicted_positive))
    fn = sum(g and (not p) for g, p in zip(gold_positive, predicted_positive))

    denominator = (2 * tp) + fp + fn
    if denominator == 0:
        return 1.0

    return (2 * tp) / denominator


def calculate_metrics(gold_records: list[dict], predictions: list[dict]) -> dict:
    if len(gold_records) != len(predictions):
        raise ValueError("Gold records and predictions must have equal lengths")

    total = len(gold_records)
    if total == 0:
        raise ValueError("Cannot evaluate an empty dataset")

    solvability_correct = 0
    gold_unclear = []
    predicted_unclear = []
    gold_technical = []
    predicted_technical = []

    citation_hits = 0
    citation_eligible = 0
    total_cost = 0.0

    for record, prediction in zip(gold_records, predictions):
        gold = record["gold"]

        predicted_solvable = prediction["solvable_by_ai"]["value"]
        if predicted_solvable == gold["solvable_by_ai"]:
            solvability_correct += 1

        # The positive class for clarity F1 is an unclear ticket.
        gold_unclear.append(not gold["is_clear"])
        predicted_unclear.append(
            not prediction["clarity"]["is_clear"]
        )

        gold_technical.append(gold["requires_technical_team"])
        predicted_technical.append(
            prediction["requires_technical_team"]
        )

        relevant_ids = set(gold.get("relevant_source_ids") or [])
        if relevant_ids:
            citation_eligible += 1
            predicted_ids = {
                citation.get("id")
                for citation in prediction.get("citations", [])
            }
            if relevant_ids.intersection(predicted_ids):
                citation_hits += 1

        total_cost += prediction.get("telemetry", {}).get(
            "cost_usd", 0.0
        )

    citation_hit_rate = (
        citation_hits / citation_eligible
        if citation_eligible
        else 0.0
    )

    return {
        "solvability_accuracy": round(solvability_correct / total, 4),
        "clarity_f1": round(
            f1_score(gold_unclear, predicted_unclear), 4
        ),
        "technical_routing_f1": round(
            f1_score(gold_technical, predicted_technical), 4
        ),
        "citation_hit_rate": round(citation_hit_rate, 4),
        "avg_cost_usd_per_ticket": round(total_cost / total, 4),
    }


def command_evaluate(args):
    gold_path = Path(args.gold)
    if not gold_path.exists():
        raise FileNotFoundError(f"Gold dataset not found: {gold_path}")

    with gold_path.open("r", encoding="utf-8") as file:
        gold_records = json.load(file)

    if not isinstance(gold_records, list):
        raise ValueError("Gold dataset must contain a JSON list")

    predictions = []

    for index, record in enumerate(gold_records, start=1):
        if not isinstance(record, dict) or not isinstance(
            record.get("input"), dict
        ):
            raise ValueError(f"Invalid gold record at position {index}")

        prediction = predict_safely(record["input"])
        predictions.append(prediction)

        print(
            f"[{index}/{len(gold_records)}] "
            f"Evaluated {prediction['ticket_id']}"
        )

    metrics = calculate_metrics(gold_records, predictions)

    result = {
        "schema_version": "1.0",
        "candidate_name": args.candidate_name,
        "dataset": gold_path.name,
        "n_tickets": len(gold_records),
        "metrics": metrics,
    }

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\nEvaluation metrics:")
    print(json.dumps(metrics, indent=2))
    print(f"\nMetrics saved to {output_path}")


def command_view(args):
    predictions_path = Path(args.predictions)
    if not predictions_path.exists():
        raise FileNotFoundError(
            f"Predictions file not found: {predictions_path}"
        )

    selected = None

    for prediction in read_jsonl(str(predictions_path)):
        if prediction.get("ticket_id") == args.ticket_id:
            selected = prediction
            break

    if selected is None:
        raise ValueError(
            f"Ticket {args.ticket_id} was not found in {predictions_path}"
        )

    visible = get_visible_prediction(
        prediction=selected,
        role=args.role,
        user=args.user,
        assigned_to=args.assigned_to,
    )

    print(json.dumps(visible, indent=2, ensure_ascii=False))


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m solution",
        description="ERP AI Support Ticket Assistant",
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    index_parser = subparsers.add_parser(
        "index",
        help="Build the historical-ticket and module-note indexes",
    )
    index_parser.add_argument(
        "--tickets",
        required=True,
        help="Path to historical tickets JSON",
    )
    index_parser.add_argument(
        "--modules",
        default="data/modules",
        help="Directory containing ERP module notes",
    )
    index_parser.set_defaults(func=command_index)

    predict_parser = subparsers.add_parser(
        "predict",
        help="Generate predictions for a JSONL input file",
    )
    predict_parser.add_argument("--input", required=True)
    predict_parser.add_argument("--output", required=True)
    predict_parser.set_defaults(func=command_predict)

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate predictions against the gold dataset",
    )
    evaluate_parser.add_argument("--gold", required=True)
    evaluate_parser.add_argument("--out", required=True)
    evaluate_parser.add_argument(
        "--candidate-name",
        default=os.getenv("CANDIDATE_NAME", "Jaya Deep K"),
    )
    evaluate_parser.set_defaults(func=command_evaluate)

    view_parser = subparsers.add_parser(
        "view",
        help="View a prediction using role-based access control",
    )
    view_parser.add_argument("--predictions", required=True)
    view_parser.add_argument("--ticket-id", required=True)
    view_parser.add_argument(
        "--role",
        required=True,
        choices=["client", "support", "functional", "developer"],
    )
    view_parser.add_argument("--user")
    view_parser.add_argument("--assigned-to")
    view_parser.set_defaults(func=command_view)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    try:
        args.func(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
