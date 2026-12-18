from solution.retrieval.retriever import hybrid_search


def retrieve_knowledge(state: dict) -> dict:

    ticket = state["ticket"]

    # Construct a query from the available ticket information.
    query_parts = [
        ticket.get("subject", ""),
        ticket.get("description", ""),
        state.get("problem_summary", ""),
        state.get("module", "")
    ]

    query_parts.extend(
        state.get("extracted_error_codes", [])
    )

    query = " ".join(
        part for part in query_parts if part
    )

    results = hybrid_search(query, top_k=5)

    return {
        "query": query,
        "retrieved_documents": results
    }
