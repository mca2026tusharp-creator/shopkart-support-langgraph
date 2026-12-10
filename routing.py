"""Deterministic conditional routing functions for the ShopKart LangGraph workflow.

Implements the three conditional routing points for Task 33.2 by reusing the
existing confidence-escalation helper (classifier.py) and exact Decimal approval
threshold check (refund_service.py) without duplicating business constants.
"""

from classifier import determine_next_route, should_escalate
from refund_service import requires_human_approval
from state import SupportState

# Canonical route labels registered in graph.py conditional edge mappings.
CLASSIFICATION_ROUTES: tuple[str, ...] = (
    "escalate_human",
    "order_status",
    "refund_policy",
    "product_rag",
    "other_help_menu",
)

REFUND_POLICY_ROUTES: tuple[str, ...] = (
    "respond",
    "escalate_human",
    "process_refund",
    "human_approval",
)

HUMAN_APPROVAL_ROUTES: tuple[str, ...] = (
    "process_refund",
    "respond",
    "escalate_human",
)


def route_after_classification(state: SupportState) -> str:
    """Routing Point 1: Branch after classify_intent using deterministic safety rules.

    - Classification failure (intent is None) -> escalate_human
    - Confidence < 0.7 -> escalate_human
    - Complaint (any confidence) -> escalate_human
    - order_status -> order_status
    - refund -> refund_policy
    - product_question -> product_rag
    - other -> other_help_menu
    """
    return determine_next_route(state)


def route_after_refund_policy(state: SupportState) -> str:
    """Routing Point 2: Branch after refund_policy evaluation.

    - Informational policy answer, clarification, or rejected refund -> respond
    - Manual review required (e.g., in-transit order or unverified damage) -> escalate_human
    - Eligible refund <= INR 2,000 -> process_refund
    - Eligible refund >  INR 2,000 -> human_approval
    """
    workflow_status = state.get("workflow_status", "")
    if workflow_status in {"policy_info_provided", "clarification_required", "refund_rejected"}:
        return "respond"
    if workflow_status == "manual_review_required":
        return "escalate_human"

    eligibility = state.get("refund_eligibility")
    if not isinstance(eligibility, dict):
        return "escalate_human" if state.get("escalate", False) else "respond"

    decision = eligibility.get("decision")
    if decision == "manual_review":
        return "escalate_human"
    if decision in {"needs_clarification", "rejected"} or not eligibility.get("eligible", False):
        return "respond"

    # Re-verify the INR 2,000 threshold deterministically using exact Decimal arithmetic.
    verified_amount = eligibility.get("refund_amount_inr", eligibility.get("refund_amount", 0.0))
    if requires_human_approval(verified_amount) or bool(eligibility.get("requires_approval", False)):
        return "human_approval"
    return "process_refund"


def route_after_human_approval(state: SupportState) -> str:
    """Routing Point 3: Branch after human_approval resumes from LangGraph interrupt.

    - Validated persistent approval (approval_status=='approved', approval_id and
      refund_request_id verified against SQLite) -> process_refund
    - Validated persistent rejection (approval_status=='rejected',
      workflow_status=='refund_rejected') -> respond
    - Invalid, missing, unverified, or inconsistent decision (including externally
      injected approval_status='approved' without verified approval_id) -> escalate_human

    Note: process_refund independently re-verifies the persistent SQLite approval
    record before recording any simulated refund transaction.
    """
    approval_status = state.get("approval_status")
    workflow_status = state.get("workflow_status", "")

    if (
        approval_status == "approved"
        and workflow_status == "approval_verified"
        and bool(state.get("approval_id"))
        and bool(state.get("refund_request_id"))
    ):
        return "process_refund"

    if approval_status == "rejected" and workflow_status == "refund_rejected":
        return "respond"

    return "escalate_human"


__all__ = [
    "CLASSIFICATION_ROUTES",
    "REFUND_POLICY_ROUTES",
    "HUMAN_APPROVAL_ROUTES",
    "should_escalate",
    "route_after_classification",
    "route_after_refund_policy",
    "route_after_human_approval",
]
