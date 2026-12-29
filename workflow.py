"""LangGraph workflow: classify, route to one handler, then log the result."""
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

import agents
from database import SupportDB
from llm import model_name


class SupportState(TypedDict, total=False):
    message: str
    customer: str
    category: str
    path: list[str]
    response: str
    ticket_number: str | None
    ticket_action: str
    trace: list[dict]


ROUTES = {
    agents.POSITIVE: "positive_feedback_handler",
    agents.NEGATIVE: "negative_feedback_handler",
    agents.QUERY: "query_handler",
}


def build_graph(db: SupportDB):
    def classifier(state: SupportState):
        category, trace = agents.classifier_agent(state["message"], db)
        return {"category": category, "path": ["classifier"], "trace": [trace]}

    def positive(state: SupportState):
        response, trace = agents.positive_feedback_agent(state["message"], state["customer"])
        return {"response": response, "ticket_action": "None",
                "path": state["path"] + ["positive_feedback_handler"],
                "trace": state["trace"] + [trace]}

    def negative(state: SupportState):
        response, number, trace = agents.negative_feedback_agent(
            state["message"], state["customer"], db)
        return {"response": response, "ticket_number": number,
                "ticket_action": "Created ticket: Unresolved",
                "path": state["path"] + ["negative_feedback_handler"],
                "trace": state["trace"] + [trace]}

    def query(state: SupportState):
        response, number, action, trace = agents.query_agent(state["message"], db)
        return {"response": response, "ticket_number": number, "ticket_action": action,
                "path": state["path"] + ["query_handler"],
                "trace": state["trace"] + [trace]}

    graph = StateGraph(SupportState)
    graph.add_node("classifier", classifier)
    graph.add_node("positive_feedback_handler", positive)
    graph.add_node("negative_feedback_handler", negative)
    graph.add_node("query_handler", query)
    graph.add_edge(START, "classifier")
    graph.add_conditional_edges(
        "classifier", lambda s: ROUTES[s["category"]], list(ROUTES.values()))
    for handler in ROUTES.values():
        graph.add_edge(handler, END)
    return graph.compile()


def handle_message(message: str, customer: str, db: SupportDB) -> dict:
    """Run one customer message through the agents and log what happened."""
    start = time.perf_counter()
    result = {"message": message, "customer": customer.strip(), "ticket_number": None}
    try:
        result = build_graph(db).invoke(result)
        success = True
    except Exception as err:
        success = False
        result.update(category="Error", path=["error"], ticket_action="None",
                      response="Sorry, something went wrong. Please try again.",
                      trace=[agents.step("Workflow", message, "", error=str(err))])
    result["success"] = success
    result["used_fallback"] = any(t["fallback"] for t in result["trace"])
    result["latency_ms"] = round((time.perf_counter() - start) * 1000)
    result["log_id"] = db.log_interaction({
        "customer_name": result["customer"], "message": message,
        "category": result["category"], "agent_path": " → ".join(result["path"]),
        "ticket_number": result["ticket_number"], "ticket_action": result["ticket_action"],
        "response": result["response"], "success": int(success),
        "used_fallback": int(result["used_fallback"]),
        "latency_ms": result["latency_ms"], "model": model_name(), "trace": result["trace"],
    })
    return result
