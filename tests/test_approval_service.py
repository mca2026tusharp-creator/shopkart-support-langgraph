"""Unit tests for the operator-side human approval service (approval_service.py)."""

from pathlib import Path

import approval_service
import database


def _seed_pending_request(tmp_path: Path, order_id: str = "ORD-1004", amount_paise: int = 349900):
    db_path = tmp_path / "approval_test.db"
    database.init_database(db_path)
    req, _ = database.get_or_create_refund_request(
        thread_id="thread-appr-1",
        order_id=order_id,
        verified_amount_paise=amount_paise,
        eligibility_outcome="requires_human_approval",
        approval_required=True,
        request_status="pending_approval",
        db_path=db_path,
    )
    return db_path, req


def test_pending_list_approve_validate_and_block_replay(tmp_path: Path) -> None:
    db_path, req = _seed_pending_request(tmp_path)

    pending = approval_service.get_pending_approvals(db_path=db_path)
    assert len(pending) == 1
    assert pending[0]["request_id"] == req["request_id"]
    assert pending[0]["order_id"] == "ORD-1004"

    approved = approval_service.approve_refund_request(
        req["request_id"],
        reviewer_id="ops_lead_1",
        reviewer_reason="Verified high-value return eligibility.",
        expected_order_id="ORD-1004",
        expected_thread_id="thread-appr-1",
        expected_amount_inr="3499.00",
        db_path=db_path,
    )
    assert approved["success"] is True
    assert approved["status"] == "approved"
    approval_id = approved["approval"]["approval_id"]

    # Validation passes before consumption
    val_ok = approval_service.validate_approval(
        req["request_id"],
        expected_order_id="ORD-1004",
        expected_thread_id="thread-appr-1",
        expected_amount_inr="3499.00",
        expected_approval_id=approval_id,
        require_approved=True,
        db_path=db_path,
    )
    assert val_ok["valid"] is True
    assert val_ok["decision"] == "approved"

    # Repeated approval submission is blocked
    repeat = approval_service.approve_refund_request(
        req["request_id"],
        reviewer_id="ops_lead_2",
        reviewer_reason="Duplicate click",
        db_path=db_path,
    )
    assert repeat["success"] is False
    assert repeat["status"] == "already_decided_or_not_pending"

    # Consuming approval during refund execution blocks replay
    tx = database.record_simulated_refund_transaction(
        request_id=req["request_id"],
        order_id="ORD-1004",
        verified_amount_paise=349900,
        processing_mode="human_approved",
        approval_id=approval_id,
        db_path=db_path,
    )
    assert tx["success"] is True

    replay = approval_service.validate_approval(
        req["request_id"],
        expected_order_id="ORD-1004",
        expected_thread_id="thread-appr-1",
        expected_amount_inr="3499.00",
        expected_approval_id=approval_id,
        require_approved=True,
        db_path=db_path,
    )
    assert replay["valid"] is False
    assert "consumed" in replay["reason"].lower()


def test_reject_and_mismatch_validation_checks(tmp_path: Path) -> None:
    db_path, req = _seed_pending_request(tmp_path)

    # Missing reviewer or reason blocked
    no_rev = approval_service.approve_refund_request(
        req["request_id"], reviewer_id="   ", reviewer_reason="Ok", db_path=db_path
    )
    assert no_rev["success"] is False
    assert no_rev["status"] == "missing_reviewer"

    # Mismatched order ID, thread ID, and amount blocked
    bad_order = approval_service.approve_refund_request(
        req["request_id"],
        reviewer_id="ops_1",
        reviewer_reason="Check",
        expected_order_id="ORD-1001",
        db_path=db_path,
    )
    assert bad_order["success"] is False
    assert bad_order["status"] == "order_id_mismatch"

    bad_thread = approval_service.approve_refund_request(
        req["request_id"],
        reviewer_id="ops_1",
        reviewer_reason="Check",
        expected_thread_id="thread-other",
        db_path=db_path,
    )
    assert bad_thread["success"] is False
    assert bad_thread["status"] == "thread_id_mismatch"

    bad_amount = approval_service.approve_refund_request(
        req["request_id"],
        reviewer_id="ops_1",
        reviewer_reason="Check",
        expected_amount_inr="500.00",
        db_path=db_path,
    )
    assert bad_amount["success"] is False
    assert bad_amount["status"] == "amount_mismatch"

    # Rejection succeeds and fails require_approved=True check
    rejected = approval_service.reject_refund_request(
        req["request_id"],
        reviewer_id="ops_1",
        reviewer_reason="Outside inspection guidelines",
        expected_order_id="ORD-1004",
        expected_thread_id="thread-appr-1",
        expected_amount_inr="3499.00",
        db_path=db_path,
    )
    assert rejected["success"] is True
    assert rejected["status"] == "rejected"

    val_require_approved = approval_service.validate_approval(
        req["request_id"],
        expected_order_id="ORD-1004",
        expected_thread_id="thread-appr-1",
        expected_amount_inr="3499.00",
        require_approved=True,
        db_path=db_path,
    )
    assert val_require_approved["valid"] is False

    logs = database.get_audit_logs(request_id=req["request_id"], db_path=db_path)
    event_types = [log["event_type"] for log in logs]
    assert "invalid_approval_blocked" in event_types
    assert "human_approval_rejected" in event_types
