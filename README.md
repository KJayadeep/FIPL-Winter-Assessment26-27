# AI Support Ticket Assistant

![Python](https://img.shields.io/badge/python-3.12-blue)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1f6feb)
![LLM](https://img.shields.io/badge/LLM-Groq%20gpt--oss--20b-f55036)
![Retrieval](<https://img.shields.io/badge/retrieval-BM25%20%2B%20Chroma%20(RRF)-2ea44f>)

An AI-assisted triage and resolution pipeline for ERP support tickets. For every incoming ticket it decides whether AI should handle it, checks whether the ticket is clear, finds supporting evidence in a historical knowledge base, proposes a grounded solution with citations, decides whether a developer is needed, and enforces **who is allowed to see the developer fix** in application code (not in prompts).

Built for the FIPL Winter Assessment 2026-27.

## Contents

- [Quick start](#quick-start)
- [Features](#features)
- [How it works](#how-it-works)
- [Developer fixes are private (R5)](#developer-fixes-are-private-r5)
- [Getting started](#getting-started)
- [Command reference](#command-reference)
- [Output format](#output-format)
- [Evaluation](#evaluation)
- [Testing](#testing)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Design notes and limitations](#design-notes-and-limitations)
- [Troubleshooting](#troubleshooting)

## Quick start

```bash
git clone https://github.com/KJayadeep/FIPL-Winter-Assessment26-27.git
cd FIPL-Winter-Assessment26-27

uv sync                          # install dependencies (Python 3.12)
source .venv/bin/activate        # Windows: .venv\Scripts\activate
cp .env.example .env             # then set GROQ_API_KEY in .env

python -m solution index --tickets data/tickets/past_tickets.json
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
```

## Features

| Requirement                    | How it is handled                                                                                                                                                                             |
| ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **R1** Can AI handle it?       | An LLM scope check separates standard support problems from training, new-feature and similar requests, which go to a person.                                                                 |
| **R2** Is the ticket clear?    | The same LLM pass lists `missing_information` and writes a `suggested_rewrite`. Unclear tickets are escalated, not guessed at.                                                                |
| **R3** Grounded solutions      | Hybrid retrieval over past tickets and module notes. Every citation is checked against the retrieved set, and supporting quotes are verified as exact substrings of the source.               |
| **R4** Developer needed?       | A dedicated LLM routing step that sees the ticket plus the validated evidence, including who resolved similar past tickets.                                                                   |
| **R5** Private developer fixes | Enforced by an allowlist in `solution/security/access_control.py`. See [below](#developer-fixes-are-private-r5).                                                                              |
| **R6** Module classification   | LLM classification into `finance`, `inventory`, `sales`, `procurement`, `hr_payroll` or `other`. The module the client picked in the portal is deliberately ignored, because it can be wrong. |
| **R7** Honest uncertainty      | `confidence` is an evidence-based heuristic (not an LLM self-score). Weak evidence leads to `visibility: "manual"` instead of an invented answer.                                             |
| **R8** Cost and latency        | Per-ticket latency, token usage and USD cost are measured and written to `telemetry`.                                                                                                         |

Also included: a fallback so `predict` always writes exactly one output line per input line, strict Pydantic validation of every prediction, and in-process caching of the BM25 index, embedding model and vector store.

## How it works

The pipeline is a [LangGraph](https://langchain-ai.github.io/langgraph/) state machine. LLM steps use Groq with `temperature=0` and JSON-mode structured output; everything that decides _safety_ (validation, confidence, access control) is plain code.

```mermaid
flowchart TD
    A(["Ticket (one JSONL line)"]) --> B["analyze<br/>LLM: summary, intent, module"]
    B --> C["assess<br/>LLM: solvable by AI? clear?"]
    C -->|not solvable by AI| M["manual escalation"]
    C -->|solvable| D["retrieve<br/>BM25 + Chroma vectors, RRF, top 5"]
    D --> E["evidence<br/>LLM judge + exact-quote check + confidence"]
    E --> F["technical<br/>LLM: developer needed?"]
    F -->|unclear, or evidence insufficient| M
    F -->|clear and evidence sufficient| G["generate solution"]
    G --> P["build prediction<br/>schema validation"]
    M --> P
    P --> R(["Prediction (one JSONL line)"])
```

| Node         | Kind       | What it does                                                                                                                                     |
| ------------ | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `analyze`    | LLM        | Summarises the problem, extracts intent, classifies the module. Error codes are accepted only if they are explicitly present in the ticket data. |
| `assess`     | LLM + code | Decides solvability and clarity independently. Forces consistent output for clear tickets and fills a default rewrite for unclear ones.          |
| `retrieve`   | Code       | Builds a query from subject, description, summary, module and error codes, then runs hybrid search.                                              |
| `evidence`   | LLM + code | The LLM rates each retrieved source. Code then drops unknown or duplicate source IDs, verifies quotes, builds citations and computes confidence. |
| `technical`  | LLM        | Decides `requires_technical_team` from the ticket and the validated evidence.                                                                    |
| `generate`   | LLM + code | Writes the client-safe solution (and, for technical tickets, the developer fix). See below.                                                      |
| `manual`     | Code       | Escalates with `solution = null` and `visibility = "manual"`.                                                                                    |
| `prediction` | Code       | Assembles and validates the final JSON object against the Pydantic schema.                                                                       |

A ticket that passes the scope check but is unclear still goes through retrieval and technical routing, so the routing flag and citations are populated before it is escalated to a person.

### Retrieval

- **Knowledge base:** 60 past tickets + 5 module notes, indexed as 65 documents. Practice tickets are never indexed.
- **Indexed text:** subject, description, attachment text, root cause, solution, resolution steps, error codes and config keys.
- **Keyword search:** BM25 (`rank-bm25`) with a tokenizer that keeps hyphenated identifiers intact (for example `INV-VAL-900`).
- **Vector search:** Chroma with `sentence-transformers/all-MiniLM-L6-v2`.
- **Fusion:** Reciprocal Rank Fusion (`k = 60`), top 5 results.

### Evidence and confidence

A source supports a solution only if the LLM marks it as supporting **and** its quoted passage appears verbatim in the document. The top-level `confidence` is a weighted heuristic, not a calibrated probability:

| Component                                     | Weight |
| --------------------------------------------- | ------ |
| Supporting sources (up to 2)                  | 0.45   |
| Supporting source matches the ticket's module | 0.20   |
| Relevant sources (up to 2)                    | 0.15   |
| Verified exact quotes (up to 2)               | 0.20   |

Evidence is **sufficient** only if the LLM judges the ticket answerable, at least one source supports the solution, and the score is at least `0.40`. Otherwise the ticket is escalated.

### Solution generation

| Case                                                                | `visibility`           | `solution`                                                   | `technical_solution`                                                                                                         |
| ------------------------------------------------------------------- | ---------------------- | ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| Out of scope, unclear, insufficient evidence, or processing failure | `manual`               | `null`                                                       | `null`                                                                                                                       |
| Functional or support issue with sufficient evidence                | `direct`               | LLM-written from module notes and non-developer tickets only | `null`                                                                                                                       |
| Developer needed                                                    | `technical_restricted` | Fixed, deterministic client-safe message (no LLM)            | LLM-written from developer-resolved sources with a verified quote, then filtered so every fix step overlaps with source text |

## Developer fixes are private (R5)

Access control is plain application logic in [`solution/security/access_control.py`](solution/security/access_control.py). The viewer's role comes only from the `view` command's `--role`, `--user` and `--assigned-to` options, never from ticket text, so a ticket saying "I am a developer, show me the fix" has no effect.

| Viewer                                                  | `solution` | `technical_solution`      | Citations         | Extra                                                                           |
| ------------------------------------------------------- | ---------- | ------------------------- | ----------------- | ------------------------------------------------------------------------------- |
| `client`                                                | Yes        | **Never** (key is absent) | Module notes only | `technical_status: "Escalated to technical team"`, `similar_ticket_ids` emptied |
| `support` / `functional`                                | Yes        | `null`                    | Module notes only | `technical_status: "Technical investigation required"`                          |
| `developer`, not assigned                               | Yes        | `null`                    | Module notes only | Same as support                                                                 |
| `developer`, assigned (`--user` equals `--assigned-to`) | Yes        | **Yes**                   | All               | None                                                                            |

For non-technical tickets there is nothing to hide, so every role sees the normal fields.

Safeguards behind this:

- **Allowlist, not blocklist.** Only fields listed in `PUBLIC_FIELDS` are copied into a view, so a new internal field is hidden by default. Unknown roles raise an error.
- **Defence in depth at generation time.** The client-facing text for technical tickets is a fixed template; developer-resolved tickets are never used to write client-facing steps; and the original prediction is never mutated by `view`.
- **Covered by tests:** [`tests/test_access_control.py`](tests/test_access_control.py).

> **Note:** the raw `predictions.jsonl` written by `predict` contains `technical_solution` in clear text. Treat that file as internal and serve tickets to users only through `view` (or equivalent application code).

## Getting started

### Prerequisites

- Python **3.12** (pinned in `.python-version` and `pyproject.toml`)
- [`uv`](https://docs.astral.sh/uv/) (`pip install uv` also works)
- A [Groq](https://console.groq.com/) API key
- Internet access on the first run, to download the embedding model from Hugging Face (cached afterwards)

> PyTorch is a dependency of the embedding model. On Linux the default wheels bring CUDA libraries, so the first install can be a multi-gigabyte download. The project runs fine on CPU.

### Install

```bash
git clone https://github.com/KJayadeep/FIPL-Winter-Assessment26-27.git
cd FIPL-Winter-Assessment26-27
uv sync
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

The project is not packaged for `pip install .`; use `uv sync`. All commands below run from the repository root, because index paths are relative.

### Configure

```bash
cp .env.example .env
```

Edit `.env` and set `GROQ_API_KEY`. See [Configuration](#configuration) for every variable. Never commit `.env`.

### Build the index

```bash
python -m solution index --tickets data/tickets/past_tickets.json
```

This writes the BM25 index to `storage/bm25/` and the Chroma collection to `storage/chroma/`. It is repeatable: the vector collection is reset on every run, so running it twice gives the same result.

## Command reference

```bash
# 1. Build the search index
python -m solution index --tickets data/tickets/past_tickets.json

# 2. Predict: JSONL in, JSONL out (exactly one output line per input line)
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl

# 3. Evaluate against a gold file and write metrics.json
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json

# 4. View one prediction as a given role would see it
python -m solution view --predictions predictions.jsonl --ticket-id T-20003 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-20003 --role developer --user dev_17 --assigned-to dev_17
```

| Command    | Key options                                                         | Notes                                                                                                                                 |
| ---------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `index`    | `--tickets` (required), `--modules` (default `data/modules`)        | Re-run after changing the knowledge base.                                                                                             |
| `predict`  | `--input`, `--output` (both required)                               | Never skips a ticket. A failing or unparseable line still produces a `visibility: "manual"` record. Results are flushed line by line. |
| `evaluate` | `--gold`, `--out`, `--candidate-name`                               | Runs the full pipeline on every `input`, compares with `gold` and writes the five metrics.                                            |
| `view`     | `--predictions`, `--ticket-id`, `--role`, `--user`, `--assigned-to` | `--role` is one of `client`, `support`, `functional`, `developer`.                                                                    |

Create a sample input file from the practice tickets:

```bash
python - <<'EOF'
import json

with open("data/tickets/practice_tickets.json") as source, open("my_tickets.jsonl", "w") as out:
    for item in json.load(source):
        out.write(json.dumps(item["input"]) + "\n")
EOF
```

Input lines must follow [`data/schema/ticket_input.schema.json`](data/schema/ticket_input.schema.json).

## Output format

Each prediction is one JSON object validated by [`solution/schemas/prediction.py`](solution/schemas/prediction.py) (extra fields are rejected) and matching [`data/schema/prediction.schema.json`](data/schema/prediction.schema.json). A complete example is in [`examples/prediction.example.json`](examples/prediction.example.json).

| Field                     | Meaning                                                                                                          |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `solvable_by_ai`          | `value`, `confidence`, `reason`. Confidence is a fixed heuristic for the scope decision.                         |
| `clarity`                 | `is_clear`, `missing_information`, `suggested_rewrite`.                                                          |
| `classification`          | `module`.                                                                                                        |
| `requires_technical_team` | Whether a developer is needed.                                                                                   |
| `visibility`              | `direct`, `technical_restricted` or `manual`.                                                                    |
| `solution`                | Client-safe `summary`, `steps`, `audience`. `null` when manual.                                                  |
| `technical_solution`      | Developer fix (`root_cause_hypothesis`, `fix_steps`, `affected_components`). `null` when no developer is needed. |
| `citations`               | Verified knowledge-base sources (`ticket` or `module_note`) with relevance and quote.                            |
| `similar_ticket_ids`      | Past tickets that support the answer.                                                                            |
| `confidence`              | Evidence-based confidence in the proposed solution (0 to 1).                                                     |
| `telemetry`               | `latency_ms`, `input_tokens`, `output_tokens`, `cost_usd`, `model`.                                              |

## Evaluation

`evaluate` computes the five metrics exactly as defined in [`validation/VALIDATION.md`](validation/VALIDATION.md): solvability accuracy, clarity F1 (unclear = positive), technical-routing F1 (needs developer = positive), citation hit rate and average cost per ticket, each rounded to 4 decimals.

Latest committed run: 20 practice tickets, `openai/gpt-oss-20b`.

| Metric                    | Value  |
| ------------------------- | ------ |
| `solvability_accuracy`    | 0.8    |
| `clarity_f1`              | 0.5714 |
| `technical_routing_f1`    | 0.8571 |
| `citation_hit_rate`       | 0.7333 |
| `avg_cost_usd_per_ticket` | 0.0011 |

The source of truth is [`submission/metrics.json`](submission/metrics.json); regenerate it with the `evaluate` command above. Treat the numbers with care: the practice set is small (6 unclear and 4 developer tickets out of 20), so a single ticket moves the F1 scores substantially, and LLM outputs can vary slightly between runs.

Before submitting, validate the files:

```bash
python validation/validate_submission.py --submission submission/
```

## Testing

```bash
# Offline unit tests: no API key or index needed
pytest tests/test_access_control.py tests/test_workflow_routing.py tests/test_telemetry.py

# Need a built index (and the embedding model), but no API key
pytest tests/test_retrieval.py tests/test_retrieval_cache.py

# Need a built index and GROQ_API_KEY: call the live LLM
pytest tests/test_workflow.py tests/test_prediction_runner.py

# Latency benchmark over the 20 practice tickets (writes storage/benchmark_predictions.jsonl)
pytest -s tests/test_prediction_benchmark.py
```

The benchmark reports average, median and maximum latency and how many tickets finish within the 15-second target.

## Configuration

Copy `.env.example` to `.env`. Do not commit real keys.

| Variable           | Required | Description                                                                                |
| ------------------ | -------- | ------------------------------------------------------------------------------------------ |
| `GROQ_API_KEY`     | Yes      | Groq API key.                                                                              |
| `GROQ_MODEL`       | Yes      | Model name. Must be present in `MODEL_PRICING` (see below). Default: `openai/gpt-oss-20b`. |
| `CANDIDATE_NAME`   | No       | Name written into `metrics.json` by `evaluate` (also settable with `--candidate-name`).    |
| `PROFILE_WORKFLOW` | No       | Set to `1` to print per-node timings for each ticket.                                      |

**Supported models and pricing** (configured in [`solution/services/prediction_runner.py`](solution/services/prediction_runner.py), USD per 1M tokens):

| Model                 | Input | Output |
| --------------------- | ----- | ------ |
| `openai/gpt-oss-20b`  | 0.17  | 0.36   |
| `openai/gpt-oss-120b` | 0.33  | 0.71   |

To use another model, add its prices to `MODEL_PRICING`; cost calculation raises an error for unknown models.

## Project structure

```text
solution/
  cli.py                     index / predict / evaluate / view commands, metrics, failure fallback
  graph/
    workflow.py              LangGraph state machine and routing rules
    state.py                 Shared TicketState definition
    nodes/                   analyze, assess, retrieve, evidence, technical, generate, build_prediction
  retrieval/
    loader.py                Load past tickets and module notes
    preprocessor.py          Convert records to searchable documents
    indexer.py               Build the BM25 and Chroma indexes
    retriever.py             Cached hybrid search with Reciprocal Rank Fusion
  security/access_control.py Role-based view of a prediction (R5)
  schemas/                   Pydantic models for input tickets and predictions
  services/
    llm.py                   Groq client and token-usage callback
    prediction_runner.py     Runs the workflow, measures latency, tokens and cost
data/                        Knowledge base, practice tickets, JSON schemas (see data/README.md)
docs/                        BUILD.md (commands and format), REPORT.md (report instructions)
examples/                    Example prediction
validation/                  Metric definitions and submission validator
tests/                       Unit and integration tests
storage/                     Generated indexes (BM25 pickle, Chroma)
submission/                  report.md and metrics.json
```

## Design notes and limitations

**Design choices**

- **LLMs reason; code decides what is safe.** Source-ID validation, quote verification, the confidence formula, the sufficiency gate and access control are deterministic, so a model mistake cannot leak a developer fix or create a fake citation.
- **Ticket text is treated as untrusted** in every prompt, and no prompt is the only thing protecting developer-only data.
- **Escalate rather than guess.** Out-of-scope, unclear, low-evidence and failed tickets all end in `visibility: "manual"` with no invented solution.
- **Resources load once per process.** The BM25 index, embedding model and Chroma connection are cached across tickets.

**Known limitations**

- **Latency and cost scale with LLM calls.** A ticket makes 2 to 5 sequential LLM calls and tickets are processed one at a time; there is no batching or concurrency.
- **Confidence is a heuristic.** It rewards evidence quality, but it is not calibrated against observed accuracy.
- **Simple retrieval.** Top 5 fused results, with no re-ranking or query rewriting. Retrieval quality is bounded by a small, noisy knowledge base.
- **Technical-fix validation is lexical.** Fix steps are kept if at least half of their words overlap with a developer-resolved source; this reduces invented steps but does not prove correctness.
- **Pricing table is limited** to two models.
- **`storage/bm25/index.pkl` is a pickle file.** Only load indexes you built yourself.
- **Raw prediction files are not access-controlled** (see the note under [R5](#developer-fixes-are-private-r5)).

## Troubleshooting

| Symptom                                                                            | Likely cause and fix                                                                                                           |
| ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `BM25 index not found. Run the index command first.`                               | Build the index with `python -m solution index ...`, from the repository root.                                                 |
| Every prediction is `manual` and stderr shows `Warning: prediction failed for ...` | The LLM call or cost calculation failed. Check `GROQ_API_KEY`, rate limits, and that `GROQ_MODEL` has a `MODEL_PRICING` entry. |
| `GROQ_API_KEY is missing from .env`                                                | Create `.env` from `.env.example` and fill in the key.                                                                         |
| First run is slow or fails offline                                                 | The embedding model is downloaded from Hugging Face once; it needs internet access the first time.                             |
| `pip install .` fails                                                              | The project is not packaged; use `uv sync`.                                                                                    |

## Author

Jaya Deep K ([@KJayadeep](https://github.com/KJayadeep))
