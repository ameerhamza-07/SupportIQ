"""Lazy adapters for the existing synchronous SupportIQ services."""


def screen_query(query: str) -> dict:
    from backend.services.security_guardrails import inspect_request

    return inspect_request(query)


def analyze_query(query: str) -> dict:
    from backend.services.ticket_intelligence import analyze_ticket

    return analyze_ticket(text=query, classifier_backend="semantic")


def run_support_pipeline(query: str) -> dict:
    from backend.services.rag_pipeline import run_safe_rag_pipeline

    return run_safe_rag_pipeline(query=query, include_similar_tickets=False)


def customer_view(result: dict) -> dict:
    from backend.services.safe_response import get_customer_view

    return get_customer_view(result)
