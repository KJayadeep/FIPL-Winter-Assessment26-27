---
candidate_name: "Kundrapu Jaya Deep"
github_repo: "https://github.com/KJayadeep/FIPL-Winter-Assessment26-27"
llm_models: ["openai/gpt-oss-20b"] # provider, model and purpose, e.g. ["OpenAI gpt-x (solutions)"]. Use ["none"] if no LLM is used.
embedding_model: "sentence-transformers/all-MiniLM-L6-v2" # e.g. "bge-small-en". Use "none" if none is used.
retrieval: "Hybrid BM25 + Chroma vector search with Reciprocal Rank Fusion (RRF_K = 60, top_k = 5)" # one line, e.g. "BM25 + vector search, top 5"
storage: ["Chroma (storage/chroma) + pickled BM25 (storage/bm25/index.pkl)"] # e.g. ["LanceDB"] or ["JSON files"]
extensions_built: [] # optional extras built, from: mcp, graphrag, smarter_retrieval, better_testing, safety, cost_speed
avg_cost_usd_per_ticket: 0.0011 # must equal the value in metrics.json
p95_latency_seconds: 0.0 # 95% of tickets complete within this many seconds
---

# Report

## 1. Summary

AI Support Ticket Assistant is a LangGraph pipeline that triages ERP support tickets. It decides whether AI should handle each ticket, checks clarity, classifies the module, and flags developer work. Using hybrid search, it proposes solutions backed by verified citations, escalating weak-evidence cases to people. Role-based access control in code keeps developer fixes private. It runs on Groq's gpt-oss-20b for roughly $0.001 per ticket.

## 2. Architecture

Each ticket flows through a LangGraph state machine. An analysis step uses the LLM to summarise the problem and classify the module. An assessment step decides whether AI can handle the ticket and whether it is clear; out-of-scope tickets go straight to manual escalation. Solvable tickets trigger retrieval from a knowledge base of 60 past tickets and 5 module notes, using BM25 and Chroma vector search fused with Reciprocal Rank Fusion. An evidence step has the LLM rate each source; code then verifies IDs and exact quotes and computes confidence. A routing step decides whether a developer is needed. Well-supported tickets get a generated solution; the rest are escalated. Predictions are schema-validated, and a separate view layer enforces role-based access.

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

## 3. How it decides

R1 (can AI handle it?): An LLM scope check separates standard support (documented features, configuration, troubleshooting) from training, new reports/features, and human-approval work. Out-of-scope tickets skip retrieval and go to manual escalation. Scope confidence uses a fixed heuristic, not the model's self-reported score.

R2 (is it clear?): The same LLM pass judges clarity independently. Vague tickets or those missing key facts (sample record, run status, scope) are flagged unclear, listing missing details and suggesting a placeholder rewrite. Code clears these fields for clear tickets and supplies a default rewrite if omitted. Unclear tickets still undergo retrieval and routing before manual escalation.

R4 (is a developer needed?): A dedicated LLM step reviews the ticket and validated evidence, including past resolvers. Database fixes, patches, worker/report-engine failures, and developer-resolved matches mean yes; settings, permissions, and documented workflows mean no. Answers require answerable evidence, one verified exact quote, and ≥ 0.40 confidence.

R5 (who sees what?): Plain code enforces access via a field allowlist, not prompts. Roles come only from command options, never ticket text. Only the assigned developer sees the technical fix. Client-facing technical responses use a fixed template, never developer-resolved tickets.

## 4. Finding the right sources

Knowledge base. The index covers 60 past tickets and 5 module notes, 65 documents in total. Each ticket is indexed with its subject, description, attachment text, root cause, solution, resolution steps, error codes and config keys. Practice tickets are never indexed.

Query. The query combines the ticket's subject, description, LLM-written problem summary, predicted module and any extracted error codes.

Hybrid search. BM25 handles exact keywords, and its tokenizer keeps identifiers like INV-VAL-900 intact. Chroma vector search using all-MiniLM-L6-v2 handles meaning when the wording differs. Reciprocal Rank Fusion (k = 60) merges both rankings into the top 5.

Why hybrid. Keyword search alone misses paraphrases, and vector search alone can blur exact error codes.

Verification. The LLM rates each result, then code rejects unknown or duplicate IDs and checks that every quote is an exact substring of the source. Only verified sources become citations.

## 5. Techniques and why

| Technique                                       | Simpler option           | Why I chose it                                                         | Evidence                               |
| ----------------------------------------------- | ------------------------ | ---------------------------------------------------------------------- | -------------------------------------- |
| Hybrid retrieval (BM25 + Chroma, RRF top 5)     | Vector-only or BM25-only | Captures both exact error/module terms and semantic similarity         | 0.7333 citation_hit_rate on 20 tickets |
| Exact-quote verification + LLM judge            | Direct RAG generation    | Prevents hallucinated citations and grounds solutions in verbatim text | Enforced in `evaluate_evidence.py`     |
| Early solvability gate (`assess_ticket`)        | Retrieve on every ticket | Skips retrieval/generation cost for out-of-scope tickets               | $0.0011 avg_cost_usd_per_ticket        |
| Schema validation (`build_prediction`)          | Raw LLM JSON output      | Guarantees every output line conforms to `prediction.py` schema        | Validated per ticket in pipeline       |
| Code-level access control (`access_control.py`) | Prompt-based restriction | Prevents ticket text prompt-injection from leaking developer fixes     | Enforced outside LLM layer             |

## 6. Results

| Metric                  | Value on practice_tickets |
| ----------------------- | ------------------------- |
| solvability_accuracy    | 0.8                       |
| clarity_f1              | 0.5714                    |
| technical_routing_f1    | 0.8571                    |
| citation_hit_rate       | 0.7333                    |
| avg_cost_usd_per_ticket | 0.0011                    |

## 7. Limitations and next steps

Weakest area — Clarity F1 (0.5714): Clarity classification is the main bottleneck compared to solvability (0.8) and technical routing (0.8571), likely due to borderline tickets lacking strict decision thresholds.

Small evaluation set: Metrics are measured on n_tickets = 20 (practice_tickets.json), so a single ticket shifts metrics by 5 percentage points.

With one more week: I would add few-shot calibration examples to check_clarity.py, run error analysis on missed citations (0.7333 hit rate) to tune chunking and RRF parameters, expand the test suite with adversarial prompt-injection tickets for R5, and record automated latency/cost telemetry (p95_latency_seconds) during benchmark runs.
