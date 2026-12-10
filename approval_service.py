"""Operator-side human approval service for high-value ShopKart refunds (> INR 2,000).

Security note (academic prototype limitation):
This service enforces a strict architectural separation between customer chat
inputs and operator reviewer decisions, backed by SQLite constraints and audit logs.
It does NOT implement production-grade reviewer authentication or RBAC — passing
a reviewer_id string identifies the operator for academic auditability only.
"""

import sqlite3
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

import database

VALID_DECISIONS: frozenset[str] = frozenset({"approved", "rejected"})


def get_pending_approvals(
    *,
    db_path: Optional[Path | str] = None,
) -> list[dict[str, Any]]:
    """Return all refund requests currently pending human reviewer approval."""
    return database.get_pending_refund_requests(db_path=db_path)


def _record_decision(
    request_id: str,
    *,
    decision: str,
    reviewer_id: str,
    reviewer_reason: str,
    expected_order_id: Optional[str] = None,
    expected_thread_id: Optional[str] = None,
    expected_amount_inr: Optional[float | int | str | Decimal] = None,
    db_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Validate and persistently record an operator approval or rejection decision."""
    if decision not in VALID_DECISIONS:
        return {
            "success": False,
            "status": "invalid_decision",
            "approval": None,
            "reason": f"Invalid decision {decision!r}. Expected 'approved' or 'rejected'.",
        }

    if not isinstance(request_id, str) or not request_id.strip():
        return {
            "success": False,
            "status": "invalid_request_id",
            "approval": None,
            "reason": "request_id is required.",
        }

    if not isinstance(reviewer_id, str) or not reviewer_id.strip():
        return {
            "success": False,
            "status": "missing_reviewer",
            "approval": None,
            "reason": "reviewer_id is required to record a reviewer decision.",
        }

    if not isinstance(reviewer_reason, str) or not reviewer_reason.strip():
        return {
            "success": False,
            "status": "missing_reason",
            "approval": None,
            "reason": "reviewer_reason is required for auditability.",
        }

    clean_req_id = request_id.strip()
    clean_reviewer = reviewer_id.strip()
    clean_reason = reviewer_reason.strip()

    expected_paise: Optional[int] = None
    if expected_amount_inr is not None:
        try:
            expected_paise = database.rupees_to_paise(expected_amount_inr)
        except ValueError as exc:
            return {
                "success": False,
                "status": "invalid_amount",
                "approval": None,
                "reason": str(exc),
            }

    conn = database.get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")

        req_row = conn.execute(
            "SELECT * FROM refund_requests WHERE request_id = ?",
            (clean_req_id,),
        ).fetchone()
        if req_row is None:
            database.record_audit_log(
                "invalid_approval_blocked",
                request_id=clean_req_id,
                actor=clean_reviewer,
                details=f"Decision '{decision}' blocked: refund request {clean_req_id} not found.",
                conn=conn,
            )
            conn.commit()
            return {
                "success": False,
                "status": "request_not_found",
                "approval": None,
                "reason": f"Refund request {clean_req_id} does not exist.",
            }

        req_order_id = req_row["order_id"]
        req_thread_id = req_row["thread_id"]
        req_amount_paise = int(req_row["verified_amount_paise"])

        # Block repeated or already-decided requests
        existing_approval = conn.execute(
            "SELECT * FROM approvals WHERE request_id = ?",
            (clean_req_id,),
        ).fetchone()
        if existing_approval is not None or req_row["request_status"] != "pending_approval":
            database.record_audit_log(
                "invalid_approval_blocked",
                thread_id=req_thread_id,
                request_id=clean_req_id,
                order_id=req_order_id,
                actor=clean_reviewer,
                details=(
                    f"Repeated or non-pending decision blocked for {clean_req_id} "
                    f"(current status: {req_row['request_status']})."
                ),
                conn=conn,
            )
            conn.commit()
            return {
                "success": False,
                "status": "already_decided_or_not_pending",
                "approval": (
                    database._row_to_approval_dict(existing_approval)
                    if existing_approval is not None
                    else None
                ),
                "reason": (
                    f"Refund request {clean_req_id} is not pending approval "
                    f"(status: {req_row['request_status']})."
                ),
            }

        # Verify caller-supplied context matches authoritative DB record
        if expected_order_id is not None and expected_order_id.strip().upper() != req_order_id:
            database.record_audit_log(
                "invalid_approval_blocked",
                thread_id=req_thread_id,
                request_id=clean_req_id,
                order_id=req_order_id,
                actor=clean_reviewer,
                details=(
                    f"Order ID mismatch: expected {expected_order_id}, actual {req_order_id}."
                ),
                conn=conn,
            )
            conn.commit()
            return {
                "success": False,
                "status": "order_id_mismatch",
                "approval": None,
                "reason": f"Order ID mismatch for request {clean_req_id}.",
            }

        if expected_thread_id is not None and expected_thread_id.strip() != req_thread_id:
            database.record_audit_log(
                "invalid_approval_blocked",
                thread_id=req_thread_id,
                request_id=clean_req_id,
                order_id=req_order_id,
                actor=clean_reviewer,
                details="Thread ID mismatch during approval submission.",
                conn=conn,
            )
            conn.commit()
            return {
                "success": False,
                "status": "thread_id_mismatch",
                "approval": None,
                "reason": f"Thread ID mismatch for request {clean_req_id}.",
            }

        if expected_paise is not None and expected_paise != req_amount_paise:
            database.record_audit_log(
                "invalid_approval_blocked",
                thread_id=req_thread_id,
                request_id=clean_req_id,
                order_id=req_order_id,
                actor=clean_reviewer,
                details=(
                    f"Amount mismatch: submitted paise={expected_paise}, "
                    f"authoritative paise={req_amount_paise}."
                ),
                conn=conn,
            )
            conn.commit()
            return {
                "success": False,
                "status": "amount_mismatch",
                "approval": None,
                "reason": (
                    f"Submitted amount does not match authoritative request amount "
                    f"(INR {database.paise_to_decimal(req_amount_paise):.2f})."
                ),
            }

        # Verify authoritative order record in SQLite still matches and is not already refunded
        order_row = conn.execute(
            "SELECT * FROM orders WHERE order_id = ?",
            (req_order_id,),
        ).fetchone()
        if (
            order_row is None
            or int(order_row["amount_paise"]) != req_amount_paise
            or order_row["refund_status"] == "processed"
            or order_row["payment_status"] == "refunded"
        ):
            database.record_audit_log(
                "invalid_approval_blocked",
                thread_id=req_thread_id,
                request_id=clean_req_id,
                order_id=req_order_id,
                actor=clean_reviewer,
                details=f"Order {req_order_id} is no longer eligible for approval (already refunded or amount changed).",
                conn=conn,
            )
            conn.commit()
            return {
                "success": False,
                "status": "order_not_eligible",
                "approval": None,
                "reason": f"Order {req_order_id} is already refunded or no longer matches request amount.",
            }

        approval_id = f"APR-{uuid.uuid4().hex[:10].upper()}"
        now = database.utc_now_iso()
        conn.execute(
            """
            INSERT INTO approvals (
                approval_id,
                request_id,
                decision,
                reviewer_id,
                reviewer_reason,
                consumed,
                decided_at
            ) VALUES (?, ?, ?, ?, ?, 0, ?)
            """,
            (approval_id, clean_req_id, decision, clean_reviewer, clean_reason, now),
        )
        conn.execute(
            """
            UPDATE refund_requests
            SET request_status = ?, updated_at = ?
            WHERE request_id = ?
            """,
            (decision, now, clean_req_id),
        )
        event_type = (
            "human_approval_accepted" if decision == "approved" else "human_approval_rejected"
        )
        database.record_audit_log(
            event_type,
            thread_id=req_thread_id,
            request_id=clean_req_id,
            order_id=req_order_id,
            actor=clean_reviewer,
            details=(
                f"Reviewer '{clean_reviewer}' recorded decision='{decision}' "
                f"({approval_id}) for {clean_req_id}: {clean_reason}"
            ),
            conn=conn,
        )

        approval_row = conn.execute(
            "SELECT * FROM approvals WHERE approval_id = ?",
            (approval_id,),
        ).fetchone()
        conn.commit()
        return {
            "success": True,
            "status": decision,
            "approval": database._row_to_approval_dict(approval_row),
            "request_id": clean_req_id,
            "thread_id": req_thread_id,
            "order_id": req_order_id,
            "verified_amount_inr": f"{database.paise_to_decimal(req_amount_paise):.2f}",
            "reason": f"Decision '{decision}' recorded persistently ({approval_id}).",
        }
    except sqlite3.IntegrityError as exc:
        conn.rollback()
        return {
            "success": False,
            "status": "already_decided_or_not_pending",
            "approval": None,
            "reason": f"Database constraint rejected duplicate decision: {exc}",
        }
    except Exception as exc:
        conn.rollback()
        return {
            "success": False,
            "status": "database_error",
            "approval": None,
            "reason": f"Failed to record decision: {exc}",
        }
    finally:
        conn.close()


def approve_refund_request(
    request_id: str,
    *,
    reviewer_id: str,
    reviewer_reason: str,
    expected_order_id: Optional[str] = None,
    expected_thread_id: Optional[str] = None,
    expected_amount_inr: Optional[float | int | str | Decimal] = None,
    db_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Operator-side function to approve a pending high-value refund request."""
    return _record_decision(
        request_id,
        decision="approved",
        reviewer_id=reviewer_id,
        reviewer_reason=reviewer_reason,
        expected_order_id=expected_order_id,
        expected_thread_id=expected_thread_id,
        expected_amount_inr=expected_amount_inr,
        db_path=db_path,
    )


def reject_refund_request(
    request_id: str,
    *,
    reviewer_id: str,
    reviewer_reason: str,
    expected_order_id: Optional[str] = None,
    expected_thread_id: Optional[str] = None,
    expected_amount_inr: Optional[float | int | str | Decimal] = None,
    db_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Operator-side function to reject a pending high-value refund request."""
    return _record_decision(
        request_id,
        decision="rejected",
        reviewer_id=reviewer_id,
        reviewer_reason=reviewer_reason,
        expected_order_id=expected_order_id,
        expected_thread_id=expected_thread_id,
        expected_amount_inr=expected_amount_inr,
        db_path=db_path,
    )


def validate_approval(
    request_id: Optional[str],
    *,
    expected_order_id: str,
    expected_thread_id: str,
    expected_amount_inr: float | int | str | Decimal,
    expected_approval_id: Optional[str] = None,
    require_approved: bool = True,
    db_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Independently verify a persistent approval record in SQLite against all invariants."""
    if not request_id or not isinstance(request_id, str):
        return {
            "valid": False,
            "decision": None,
            "approval_id": None,
            "reason": "Missing refund request ID.",
        }

    req = database.get_refund_request_by_id(request_id, db_path=db_path)
    if req is None:
        return {
            "valid": False,
            "decision": None,
            "approval_id": None,
            "reason": f"Refund request {request_id} was not found.",
        }

    try:
        expected_paise = database.rupees_to_paise(expected_amount_inr)
    except ValueError as exc:
        return {
            "valid": False,
            "decision": None,
            "approval_id": None,
            "reason": str(exc),
        }

    if req["order_id"] != expected_order_id.strip().upper():
        return {
            "valid": False,
            "decision": None,
            "approval_id": None,
            "reason": "Order ID does not match the persistent refund request.",
        }

    if req["thread_id"] != expected_thread_id:
        return {
            "valid": False,
            "decision": None,
            "approval_id": None,
            "reason": "Thread ID does not match the persistent refund request.",
        }

    if req["verified_amount_paise"] != expected_paise:
        return {
            "valid": False,
            "decision": None,
            "approval_id": None,
            "reason": "Refund amount does not match the authoritative refund request amount.",
        }

    order = database.get_order_by_id(expected_order_id, db_path=db_path)
    if order is None or order["amount_paise"] != expected_paise:
        return {
            "valid": False,
            "decision": None,
            "approval_id": None,
            "reason": "Order record in SQLite is missing or amount does not match.",
        }

    approval = database.get_approval_for_request(request_id, db_path=db_path)
    if approval is None:
        return {
            "valid": False,
            "decision": None,
            "approval_id": None,
            "reason": f"No persistent reviewer decision exists for request {request_id}.",
        }

    if expected_approval_id is not None and approval["approval_id"] != expected_approval_id:
        return {
            "valid": False,
            "decision": approval["decision"],
            "approval_id": approval["approval_id"],
            "reason": "Provided approval_id does not match the persistent approval record.",
        }

    if approval["decision"] not in VALID_DECISIONS:
        return {
            "valid": False,
            "decision": None,
            "approval_id": approval["approval_id"],
            "reason": "Stored approval decision is invalid.",
        }

    if not approval["reviewer_id"].strip():
        return {
            "valid": False,
            "decision": approval["decision"],
            "approval_id": approval["approval_id"],
            "reason": "Stored approval is missing reviewer identifier.",
        }

    if approval["consumed"]:
        return {
            "valid": False,
            "decision": approval["decision"],
            "approval_id": approval["approval_id"],
            "reason": f"Approval {approval['approval_id']} has already been consumed.",
        }

    if req["request_status"] in {"completed", "failed", "cancelled"}:
        return {
            "valid": False,
            "decision": approval["decision"],
            "approval_id": approval["approval_id"],
            "reason": f"Refund request {request_id} is already in terminal status '{req['request_status']}'.",
        }

    if require_approved and approval["decision"] != "approved":
        return {
            "valid": False,
            "decision": approval["decision"],
            "approval_id": approval["approval_id"],
            "reason": f"Request {request_id} was '{approval['decision']}', not approved.",
        }

    return {
        "valid": True,
        "decision": approval["decision"],
        "approval_id": approval["approval_id"],
        "reviewer_id": approval["reviewer_id"],
        "reviewer_reason": approval["reviewer_reason"],
        "reason": f"Persistent {approval['decision']} decision ({approval['approval_id']}) verified.",
    }
