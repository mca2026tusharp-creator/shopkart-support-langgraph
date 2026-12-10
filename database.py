"""SQLite persistence layer for ShopKart Customer Support (Phase 5).

Manages five relational tables with foreign keys, unique constraints, exact
integer-paise monetary storage, idempotent seed loading from data/orders.json,
atomic simulated refund transactions, and audit logging.

All refund transactions recorded here are simulated prototype transactions only;
no real payment gateway or financial transfer is ever invoked.
"""

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Optional

import config

_TWO_PLACES = Decimal("0.01")
_PAISE_MULTIPLIER = Decimal("100")


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rupees_to_paise(amount: float | int | str | Decimal) -> int:
    """Convert an INR rupee amount to exact integer paise (e.g., 1999.00 -> 199900)."""
    try:
        dec = Decimal(str(amount)).quantize(_TWO_PLACES)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid INR amount: {amount!r}") from exc
    if dec < Decimal("0.00"):
        raise ValueError(f"Monetary amount cannot be negative: {amount!r}")
    return int(dec * _PAISE_MULTIPLIER)


def paise_to_decimal(paise: int) -> Decimal:
    """Convert exact integer paise to a two-decimal Decimal rupee amount."""
    return (Decimal(int(paise)) / _PAISE_MULTIPLIER).quantize(_TWO_PLACES)


def paise_to_float(paise: int) -> float:
    """Convert exact integer paise to float rupees for JSON/state display."""
    return float(paise_to_decimal(paise))


def resolve_db_path(db_path: Optional[Path | str] = None) -> Path:
    """Resolve the SQLite application database path (defaults to data/shopkart.db)."""
    return Path(db_path) if db_path is not None else config.APP_DB_PATH


def get_connection(db_path: Optional[Path | str] = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign key enforcement enabled."""
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_database(
    db_path: Optional[Path | str] = None,
    *,
    seed_orders: bool = True,
) -> dict[str, Any]:
    """Create tables if needed and idempotently seed orders from data/orders.json.

    Repeated calls never duplicate rows and never overwrite completed refunds
    or updated order statuses already stored in SQLite.
    """
    path = resolve_db_path(db_path)
    conn = get_connection(path)
    try:
        conn.executescript(
            """
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                product_id TEXT NOT NULL,
                product_name TEXT NOT NULL,
                amount_paise INTEGER NOT NULL CHECK (amount_paise >= 0),
                order_status TEXT NOT NULL,
                payment_status TEXT NOT NULL,
                order_date TEXT NOT NULL,
                delivery_date TEXT,
                refund_status TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS refund_requests (
                request_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL UNIQUE,
                order_id TEXT NOT NULL REFERENCES orders(order_id),
                verified_amount_paise INTEGER NOT NULL CHECK (verified_amount_paise >= 0),
                eligibility_outcome TEXT NOT NULL,
                approval_required INTEGER NOT NULL CHECK (approval_required IN (0, 1)),
                request_status TEXT NOT NULL CHECK (
                    request_status IN (
                        'pending_approval',
                        'approved',
                        'rejected',
                        'processing_ready',
                        'completed',
                        'failed',
                        'cancelled'
                    )
                ),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS approvals (
                approval_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL UNIQUE REFERENCES refund_requests(request_id),
                decision TEXT NOT NULL CHECK (decision IN ('approved', 'rejected')),
                reviewer_id TEXT NOT NULL CHECK (length(trim(reviewer_id)) > 0),
                reviewer_reason TEXT NOT NULL CHECK (length(trim(reviewer_reason)) > 0),
                consumed INTEGER NOT NULL DEFAULT 0 CHECK (consumed IN (0, 1)),
                decided_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS refunds (
                transaction_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL UNIQUE REFERENCES refund_requests(request_id),
                order_id TEXT NOT NULL UNIQUE REFERENCES orders(order_id),
                verified_amount_paise INTEGER NOT NULL CHECK (verified_amount_paise >= 0),
                processing_mode TEXT NOT NULL CHECK (
                    processing_mode IN ('automatic', 'human_approved')
                ),
                transaction_status TEXT NOT NULL CHECK (
                    transaction_status IN ('simulated_completed')
                ),
                is_simulated INTEGER NOT NULL DEFAULT 1 CHECK (is_simulated = 1),
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                thread_id TEXT,
                request_id TEXT,
                order_id TEXT,
                actor TEXT NOT NULL,
                details TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

        inserted_count = 0
        if seed_orders:
            with config.ORDERS_FILE.open("r", encoding="utf-8") as file:
                seed_records = json.load(file)

            with conn:
                for rec in seed_records:
                    cursor = conn.execute(
                        """
                        INSERT OR IGNORE INTO orders (
                            order_id,
                            customer_id,
                            product_id,
                            product_name,
                            amount_paise,
                            order_status,
                            payment_status,
                            order_date,
                            delivery_date,
                            refund_status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec["order_id"].strip().upper(),
                            rec["customer_id"],
                            rec["product_id"],
                            rec["product_name"],
                            rupees_to_paise(rec["order_amount"]),
                            rec["order_status"],
                            rec["payment_status"],
                            rec["order_date"],
                            rec["delivery_date"],
                            rec["refund_status"],
                        ),
                    )
                    inserted_count += cursor.rowcount

        total_orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        return {
            "db_path": str(path),
            "inserted_orders": inserted_count,
            "total_orders": int(total_orders),
        }
    finally:
        conn.close()


def _row_to_order_dict(
    row: sqlite3.Row,
    *,
    include_internal: bool = False,
) -> dict[str, Any]:
    """Convert an orders table row into an application dictionary."""
    amount_paise = int(row["amount_paise"])
    order_dict: dict[str, Any] = {
        "order_id": row["order_id"],
        "product_id": row["product_id"],
        "product_name": row["product_name"],
        "order_amount": paise_to_float(amount_paise),
        "amount_paise": amount_paise,
        "order_status": row["order_status"],
        "payment_status": row["payment_status"],
        "order_date": row["order_date"],
        "delivery_date": row["delivery_date"],
        "refund_status": row["refund_status"],
    }
    if include_internal:
        order_dict["customer_id"] = row["customer_id"]
    return order_dict


def _row_to_request_dict(row: sqlite3.Row) -> dict[str, Any]:
    amount_paise = int(row["verified_amount_paise"])
    return {
        "request_id": row["request_id"],
        "thread_id": row["thread_id"],
        "order_id": row["order_id"],
        "verified_amount_paise": amount_paise,
        "verified_amount": paise_to_float(amount_paise),
        "verified_amount_inr": f"{paise_to_decimal(amount_paise):.2f}",
        "eligibility_outcome": row["eligibility_outcome"],
        "approval_required": bool(row["approval_required"]),
        "request_status": row["request_status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _row_to_approval_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "approval_id": row["approval_id"],
        "request_id": row["request_id"],
        "decision": row["decision"],
        "reviewer_id": row["reviewer_id"],
        "reviewer_reason": row["reviewer_reason"],
        "consumed": bool(row["consumed"]),
        "decided_at": row["decided_at"],
    }


def _row_to_refund_dict(row: sqlite3.Row) -> dict[str, Any]:
    amount_paise = int(row["verified_amount_paise"])
    return {
        "transaction_id": row["transaction_id"],
        "request_id": row["request_id"],
        "order_id": row["order_id"],
        "verified_amount_paise": amount_paise,
        "verified_amount": paise_to_float(amount_paise),
        "verified_amount_inr": f"{paise_to_decimal(amount_paise):.2f}",
        "processing_mode": row["processing_mode"],
        "transaction_status": row["transaction_status"],
        "is_simulated": bool(row["is_simulated"]),
        "created_at": row["created_at"],
    }


def record_audit_log(
    event_type: str,
    *,
    details: str,
    actor: str = "system",
    thread_id: Optional[str] = None,
    request_id: Optional[str] = None,
    order_id: Optional[str] = None,
    db_path: Optional[Path | str] = None,
    conn: Optional[sqlite3.Connection] = None,
) -> int:
    """Append a structured, credential-free event to audit_logs."""
    owns_conn = conn is None
    active_conn = conn if conn is not None else get_connection(db_path)
    try:
        cursor = active_conn.execute(
            """
            INSERT INTO audit_logs (
                event_type, thread_id, request_id, order_id, actor, details, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (event_type, thread_id, request_id, order_id, actor, details, utc_now_iso()),
        )
        if owns_conn:
            active_conn.commit()
        return int(cursor.lastrowid)
    finally:
        if owns_conn:
            active_conn.close()


def get_audit_logs(
    *,
    order_id: Optional[str] = None,
    request_id: Optional[str] = None,
    thread_id: Optional[str] = None,
    db_path: Optional[Path | str] = None,
) -> list[dict[str, Any]]:
    """Query audit logs with optional filters in chronological order."""
    conn = get_connection(db_path)
    try:
        clauses: list[str] = []
        params: list[Any] = []
        if order_id is not None:
            clauses.append("order_id = ?")
            params.append(order_id.upper())
        if request_id is not None:
            clauses.append("request_id = ?")
            params.append(request_id)
        if thread_id is not None:
            clauses.append("thread_id = ?")
            params.append(thread_id)

        sql = "SELECT * FROM audit_logs"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY log_id ASC"
        rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_order_by_id(
    order_id: str,
    *,
    include_internal: bool = False,
    db_path: Optional[Path | str] = None,
) -> Optional[dict[str, Any]]:
    """Fetch an authoritative order record from SQLite."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM orders WHERE order_id = ?",
            (order_id.strip().upper(),),
        ).fetchone()
        if row is None:
            return None
        return _row_to_order_dict(row, include_internal=include_internal)
    finally:
        conn.close()


def get_refund_request_by_id(
    request_id: str,
    *,
    db_path: Optional[Path | str] = None,
) -> Optional[dict[str, Any]]:
    """Fetch a refund_requests record by primary key."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM refund_requests WHERE request_id = ?",
            (request_id,),
        ).fetchone()
        return _row_to_request_dict(row) if row is not None else None
    finally:
        conn.close()


def get_refund_request_by_thread_id(
    thread_id: str,
    *,
    db_path: Optional[Path | str] = None,
) -> Optional[dict[str, Any]]:
    """Fetch a refund_requests record by LangGraph thread_id."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM refund_requests WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        return _row_to_request_dict(row) if row is not None else None
    finally:
        conn.close()


def get_or_create_refund_request(
    *,
    thread_id: str,
    order_id: str,
    verified_amount_paise: int,
    eligibility_outcome: str,
    approval_required: bool,
    request_status: str,
    db_path: Optional[Path | str] = None,
) -> tuple[dict[str, Any], bool]:
    """Idempotently fetch or create a refund request keyed by thread_id.

    Because LangGraph re-enters an interrupted node from the start during resume,
    this function guarantees repeated entry for the same thread_id returns the
    existing request without creating duplicate rows or duplicate audit logs.
    """
    normalized_order_id = order_id.strip().upper()
    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            "SELECT * FROM refund_requests WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if existing is not None:
            conn.commit()
            return _row_to_request_dict(existing), False

        request_id = f"REQ-{uuid.uuid4().hex[:10].upper()}"
        now = utc_now_iso()
        conn.execute(
            """
            INSERT INTO refund_requests (
                request_id,
                thread_id,
                order_id,
                verified_amount_paise,
                eligibility_outcome,
                approval_required,
                request_status,
                created_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_id,
                thread_id,
                normalized_order_id,
                int(verified_amount_paise),
                eligibility_outcome,
                1 if approval_required else 0,
                request_status,
                now,
                now,
            ),
        )
        record_audit_log(
            "refund_request_created",
            thread_id=thread_id,
            request_id=request_id,
            order_id=normalized_order_id,
            actor="workflow",
            details=(
                f"Created refund request {request_id} for {normalized_order_id} "
                f"(INR {paise_to_decimal(verified_amount_paise):.2f}, "
                f"approval_required={approval_required})."
            ),
            conn=conn,
        )
        if approval_required and request_status == "pending_approval":
            record_audit_log(
                "human_approval_requested",
                thread_id=thread_id,
                request_id=request_id,
                order_id=normalized_order_id,
                actor="workflow",
                details=(
                    f"Human approval requested for {request_id} "
                    f"(INR {paise_to_decimal(verified_amount_paise):.2f} > INR 2000.00)."
                ),
                conn=conn,
            )

        row = conn.execute(
            "SELECT * FROM refund_requests WHERE request_id = ?",
            (request_id,),
        ).fetchone()
        conn.commit()
        return _row_to_request_dict(row), True
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_pending_refund_requests(
    *,
    db_path: Optional[Path | str] = None,
) -> list[dict[str, Any]]:
    """Return all refund requests currently awaiting human approval."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT rr.*, o.product_name, o.order_status, o.payment_status, o.refund_status
            FROM refund_requests rr
            JOIN orders o ON o.order_id = rr.order_id
            WHERE rr.request_status = 'pending_approval'
            ORDER BY rr.created_at ASC
            """
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = _row_to_request_dict(row)
            item["product_name"] = row["product_name"]
            item["order_status"] = row["order_status"]
            item["payment_status"] = row["payment_status"]
            item["refund_status"] = row["refund_status"]
            results.append(item)
        return results
    finally:
        conn.close()


def get_approval_for_request(
    request_id: str,
    *,
    db_path: Optional[Path | str] = None,
) -> Optional[dict[str, Any]]:
    """Fetch the approval record associated with a refund request, if any."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM approvals WHERE request_id = ?",
            (request_id,),
        ).fetchone()
        return _row_to_approval_dict(row) if row is not None else None
    finally:
        conn.close()


def get_refund_by_order_id(
    order_id: str,
    *,
    db_path: Optional[Path | str] = None,
) -> Optional[dict[str, Any]]:
    """Fetch the simulated refund transaction for an order, if recorded."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM refunds WHERE order_id = ?",
            (order_id.strip().upper(),),
        ).fetchone()
        return _row_to_refund_dict(row) if row is not None else None
    finally:
        conn.close()


def get_refund_by_request_id(
    request_id: str,
    *,
    db_path: Optional[Path | str] = None,
) -> Optional[dict[str, Any]]:
    """Fetch the simulated refund transaction for a specific refund request."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM refunds WHERE request_id = ?",
            (request_id,),
        ).fetchone()
        return _row_to_refund_dict(row) if row is not None else None
    finally:
        conn.close()


def record_simulated_refund_transaction(
    *,
    request_id: str,
    order_id: str,
    verified_amount_paise: int,
    processing_mode: str,
    approval_id: Optional[str] = None,
    db_path: Optional[Path | str] = None,
    _fail_after_refund_insert: bool = False,
) -> dict[str, Any]:
    """Atomically record a simulated refund and update order, request, and approval status.

    Uses BEGIN IMMEDIATE so concurrent attempts against the same order serialize
    cleanly and database UNIQUE constraints guarantee at most one simulated refund
    per order_id. Any error rolls back the entire transaction cleanly.
    """
    if processing_mode not in {"automatic", "human_approved"}:
        raise ValueError(f"Unsupported processing_mode: {processing_mode!r}")

    normalized_order_id = order_id.strip().upper()
    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")

        req_row = conn.execute(
            "SELECT * FROM refund_requests WHERE request_id = ?",
            (request_id,),
        ).fetchone()
        if req_row is None:
            conn.rollback()
            return {
                "success": False,
                "status": "request_not_found",
                "transaction": None,
                "reason": f"Refund request {request_id} does not exist.",
            }

        # Crash-recovery idempotency: if THIS exact request already recorded a refund,
        # recognize the completed transaction safely without creating a duplicate.
        existing_for_request = conn.execute(
            "SELECT * FROM refunds WHERE request_id = ?",
            (request_id,),
        ).fetchone()
        if existing_for_request is not None:
            conn.commit()
            return {
                "success": True,
                "status": "already_completed_for_request",
                "transaction": _row_to_refund_dict(existing_for_request),
                "reason": (
                    f"Simulated refund {existing_for_request['transaction_id']} was already "
                    f"recorded for request {request_id}."
                ),
            }

        order_row = conn.execute(
            "SELECT * FROM orders WHERE order_id = ?",
            (normalized_order_id,),
        ).fetchone()
        if order_row is None:
            conn.rollback()
            return {
                "success": False,
                "status": "order_not_found",
                "transaction": None,
                "reason": f"Order {normalized_order_id} was not found in SQLite.",
            }

        # Block duplicate refunds on the same order (either pre-refunded or another request)
        existing_for_order = conn.execute(
            "SELECT * FROM refunds WHERE order_id = ?",
            (normalized_order_id,),
        ).fetchone()
        if (
            existing_for_order is not None
            or order_row["refund_status"] == "processed"
            or order_row["payment_status"] == "refunded"
        ):
            record_audit_log(
                "duplicate_refund_blocked",
                thread_id=req_row["thread_id"],
                request_id=request_id,
                order_id=normalized_order_id,
                actor="refund_executor",
                details=f"Blocked duplicate refund attempt for already-refunded order {normalized_order_id}.",
                conn=conn,
            )
            conn.execute(
                "UPDATE refund_requests SET request_status = 'failed', updated_at = ? WHERE request_id = ?",
                (utc_now_iso(), request_id),
            )
            conn.commit()
            return {
                "success": False,
                "status": "duplicate_refund_blocked",
                "transaction": (
                    _row_to_refund_dict(existing_for_order)
                    if existing_for_order is not None
                    else None
                ),
                "reason": f"Order {normalized_order_id} has already been refunded.",
            }

        # Verify authoritative payment status and amount in SQLite
        if order_row["payment_status"] != "paid":
            conn.rollback()
            return {
                "success": False,
                "status": "order_unpaid",
                "transaction": None,
                "reason": f"Order {normalized_order_id} is not paid and cannot be refunded.",
            }

        if (
            int(order_row["amount_paise"]) != int(verified_amount_paise)
            or int(req_row["verified_amount_paise"]) != int(verified_amount_paise)
            or req_row["order_id"] != normalized_order_id
        ):
            record_audit_log(
                "invalid_approval_blocked",
                thread_id=req_row["thread_id"],
                request_id=request_id,
                order_id=normalized_order_id,
                actor="refund_executor",
                details="Amount or order_id mismatch detected during refund execution.",
                conn=conn,
            )
            conn.commit()
            return {
                "success": False,
                "status": "amount_mismatch",
                "transaction": None,
                "reason": "Verified refund amount or order ID does not match authoritative SQLite records.",
            }

        # Enforce mandatory approval verification inside the atomic transaction for > INR 2,000
        threshold_paise = rupees_to_paise(config.REFUND_APPROVAL_THRESHOLD_INR)
        if int(verified_amount_paise) > threshold_paise:
            if processing_mode != "human_approved":
                record_audit_log(
                    "invalid_approval_blocked",
                    thread_id=req_row["thread_id"],
                    request_id=request_id,
                    order_id=normalized_order_id,
                    actor="refund_executor",
                    details="Blocked automatic refund attempt for amount exceeding INR 2,000.",
                    conn=conn,
                )
                conn.commit()
                return {
                    "success": False,
                    "status": "approval_required",
                    "transaction": None,
                    "reason": "Refunds above INR 2,000 require persistent human approval.",
                }

            approval_row = conn.execute(
                "SELECT * FROM approvals WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if (
                approval_row is None
                or approval_row["decision"] != "approved"
                or int(approval_row["consumed"]) != 0
                or (approval_id is not None and approval_row["approval_id"] != approval_id)
            ):
                record_audit_log(
                    "invalid_approval_blocked",
                    thread_id=req_row["thread_id"],
                    request_id=request_id,
                    order_id=normalized_order_id,
                    actor="refund_executor",
                    details="Blocked refund execution due to missing, unapproved, mismatched, or consumed approval.",
                    conn=conn,
                )
                conn.commit()
                return {
                    "success": False,
                    "status": "invalid_approval",
                    "transaction": None,
                    "reason": "A valid, unconsumed persistent human approval is required.",
                }

            conn.execute(
                "UPDATE approvals SET consumed = 1 WHERE approval_id = ?",
                (approval_row["approval_id"],),
            )

        now = utc_now_iso()
        transaction_id = f"SIM-REF-{uuid.uuid4().hex[:10].upper()}"
        conn.execute(
            """
            INSERT INTO refunds (
                transaction_id,
                request_id,
                order_id,
                verified_amount_paise,
                processing_mode,
                transaction_status,
                is_simulated,
                created_at
            ) VALUES (?, ?, ?, ?, ?, 'simulated_completed', 1, ?)
            """,
            (
                transaction_id,
                request_id,
                normalized_order_id,
                int(verified_amount_paise),
                processing_mode,
                now,
            ),
        )

        # Controlled test hook to prove complete atomic SQLite rollback on mid-transaction error
        if _fail_after_refund_insert:
            raise sqlite3.OperationalError("Simulated database failure mid-transaction")

        conn.execute(
            """
            UPDATE orders
            SET refund_status = 'processed', payment_status = 'refunded'
            WHERE order_id = ?
            """,
            (normalized_order_id,),
        )
        conn.execute(
            """
            UPDATE refund_requests
            SET request_status = 'completed', updated_at = ?
            WHERE request_id = ?
            """,
            (now, request_id),
        )
        record_audit_log(
            "refund_recorded",
            thread_id=req_row["thread_id"],
            request_id=request_id,
            order_id=normalized_order_id,
            actor="refund_executor",
            details=(
                f"Simulated refund {transaction_id} recorded for {normalized_order_id} "
                f"(INR {paise_to_decimal(verified_amount_paise):.2f}, mode={processing_mode})."
            ),
            conn=conn,
        )

        tx_row = conn.execute(
            "SELECT * FROM refunds WHERE transaction_id = ?",
            (transaction_id,),
        ).fetchone()
        conn.commit()
        return {
            "success": True,
            "status": "simulated_completed",
            "transaction": _row_to_refund_dict(tx_row),
            "reason": f"Simulated refund {transaction_id} recorded successfully.",
        }
    except sqlite3.IntegrityError as exc:
        conn.rollback()
        return {
            "success": False,
            "status": "duplicate_refund_blocked",
            "transaction": None,
            "reason": f"Database constraint prevented duplicate refund: {exc}",
        }
    except Exception as exc:
        conn.rollback()
        return {
            "success": False,
            "status": "transaction_failed",
            "transaction": None,
            "reason": f"Database transaction failed and was rolled back: {exc}",
        }
    finally:
        conn.close()
