"""Deterministic unit tests for the three conditional routing points (routing.py)."""

import pytest

import routing
from state import create_initial_state


@pytest.mark.parametrize(
    ("intent", "confidence", "escalate", "expected"),
    [
        ("order_status", 0.95, False, "order_status"),
        ("refund", 0.92, False, "refund_policy"),
        ("product_question", 0.88, False, "product_rag"),
        ("other", 0.85, False, "other_help_menu"),
        # Exact confidence boundaries
        ("order_status", 0.69, False, "escalate_human"),
        ("order_status", 0.70, False, "order_status"),
        ("order_status", 0.71, False, "order_status"),
        # Complaints always escalate regardless of confidence
        ("complaint", 0.99, False, "escalate_human"),
        ("complaint", 1.0, False, "escalate_human"),
        # Classification failure always escalates
        (None, 0.0, True, "escalate_human"),
        (None, 0.95, False, "escalate_human"),
        # Explicit escalation flag respected
        ("other", 0.95, True, "escalate_human"),
    ],
)
def test_route_after_classification(intent, confidence, escalate, expected) -> None:
    state = create_initial_state("Test message")
    state["intent"] = intent
    state["confidence"] = confidence
    state["escalate"] = escalate
    assert routing.route_after_classification(state) == expected


@pytest.mark.parametrize(
    ("workflow_status", "eligibility", "expected"),
    [
        ("policy_info_provided", None, "respond"),
        ("clarification_required", None, "respond"),
        ("refund_rejected", {"eligible": False, "decision": "rejected", "refund_amount": 0.0}, "respond"),
        ("manual_review_required", {"eligible": False, "decision": "manual_review", "refund_amount": 0.0}, "escalate_human"),
        (
            "refund_auto_eligible",
            {"eligible": True, "decision": "auto_eligible", "refund_amount": 1999.0, "refund_amount_inr": "1999.00", "requires_approval": False},
            "process_refund",
        ),
        (
            "refund_auto_eligible",
            {"eligible": True, "decision": "auto_eligible", "refund_amount": 2000.0, "refund_amount_inr": "2000.00", "requires_approval": False},
            "process_refund",
        ),
        (
            "refund_requires_approval",
            {"eligible": True, "decision": "requires_human_approval", "refund_amount": 2001.0, "refund_amount_inr": "2001.00", "requires_approval": True},
            "human_approval",
        ),
        (
            "refund_requires_approval",
            {"eligible": True, "decision": "requires_human_approval", "refund_amount": 3499.0, "refund_amount_inr": "3499.00", "requires_approval": True},
            "human_approval",
        ),
        # Even if requires_approval flag were tampered to False, Decimal amount > 2000 forces human_approval
        (
            "refund_auto_eligible",
            {"eligible": True, "decision": "auto_eligible", "refund_amount": 2000.01, "refund_amount_inr": "2000.01", "requires_approval": False},
            "human_approval",
        ),
    ],
)
def test_route_after_refund_policy(workflow_status, eligibility, expected) -> None:
    state = create_initial_state("Refund test")
    state["workflow_status"] = workflow_status
    state["refund_eligibility"] = eligibility
    assert routing.route_after_refund_policy(state) == expected


@pytest.mark.parametrize(
    ("approval_status", "workflow_status", "approval_id", "request_id", "expected"),
    [
        # Validated persistent approval -> process_refund (enabled in Phase 5)
        ("approved", "approval_verified", "APR-123", "REQ-123", "process_refund"),
        # Validated persistent rejection -> respond without refund
        ("rejected", "refund_rejected", "APR-124", "REQ-124", "respond"),
        # Untrusted/externally injected 'approved' without verified approval_id -> escalate_human
        ("approved", "", None, None, "escalate_human"),
        ("approved", "classified", "APR-FAKE", None, "escalate_human"),
        # Pending or invalid values leaving human_approval unexpectedly -> escalate_human
        ("pending", "pending_human_approval", None, "REQ-125", "escalate_human"),
        ("not_required", "", None, None, "escalate_human"),
        ("unexpected_value", "", None, None, "escalate_human"),
    ],
)
def test_route_after_human_approval(
    approval_status, workflow_status, approval_id, request_id, expected
) -> None:
    state = create_initial_state("High-value refund")
    state["approval_status"] = approval_status
    state["workflow_status"] = workflow_status
    state["approval_id"] = approval_id
    state["refund_request_id"] = request_id
    assert routing.route_after_human_approval(state) == expected
