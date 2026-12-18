
import time

from langgraph.graph import StateGraph, START, END

from solution.graph.state import TicketState

from solution.graph.nodes.analyze_ticket import analyze_ticket
from solution.graph.nodes.assess_ticket import assess_ticket
from solution.graph.nodes.retrieve_knowledge import retrieve_knowledge
from solution.graph.nodes.evaluate_evidence import evaluate_evidence
from solution.graph.nodes.technical_routing import technical_routing
from solution.graph.nodes.generate_solution import generate_solution
from solution.graph.nodes.build_prediction import build_prediction



def route_after_scope(state: TicketState):
    if not state.get("solvable_by_ai", False):
        return "manual"

    if not state.get("is_clear", False):
        return "manual"

    return "retrieve"


def route_after_assess(state: TicketState):
    """Run retrieval for all AI-solvable tickets, even unclear ones."""
    if not state.get("solvable_by_ai", False):
        return "manual"

    return "retrieve"


def route_after_technical(state: TicketState):
    if not state.get("is_clear", False):
        return "manual"

    if not state.get("evidence_sufficient", False):
        return "manual"

    return "generate"


def manual_escalation(state: TicketState):
    requires_tech = (
        bool(state.get("requires_technical_team", False))
        if state.get("solvable_by_ai", False)
        else False
    )
    return {
        "requires_technical_team": requires_tech,
        "solution": None,
        "technical_solution": None,
        "visibility": "manual",
    }


def profile_node(name, node_function):
    def wrapped(state):
        start = time.perf_counter()

        updates = node_function(state)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        timings = dict(state.get("node_timings", {}))
        timings[name] = round(elapsed_ms, 2)

        return {
            **updates,
            "node_timings": timings,
        }

    return wrapped


def build_workflow():
    graph = StateGraph(TicketState)

    graph.add_node(
        "analyze",
        profile_node("analyze", analyze_ticket)
    )

    graph.add_node(
        "assess",
        profile_node("assess", assess_ticket)
    )

    graph.add_node(
        "retrieve",
        profile_node("retrieve", retrieve_knowledge)
    )

    graph.add_node(
        "evidence",
        profile_node("evidence", evaluate_evidence)
    )

    graph.add_node(
        "technical",
        profile_node("technical", technical_routing)
    )

    graph.add_node(
        "generate",
        profile_node("generate", generate_solution)
    )

    graph.add_node(
        "manual",
        profile_node("manual", manual_escalation)
    )

    graph.add_node(
        "prediction",
        profile_node("prediction", build_prediction)
    )

    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "assess")

    graph.add_conditional_edges(
        "assess",
        route_after_assess,
        {
            "manual": "manual",
            "retrieve": "retrieve",
        },
    )

    graph.add_edge("retrieve", "evidence")
    graph.add_edge("evidence", "technical")

    graph.add_conditional_edges(
        "technical",
        route_after_technical,
        {
            "manual": "manual",
            "generate": "generate",
        },
    )

    graph.add_edge("generate", "prediction")
    graph.add_edge("manual", "prediction")

    graph.add_edge("prediction", END)

    return graph.compile()


workflow = build_workflow()
