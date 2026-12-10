"""Unit tests for SQLite persistence, constraints, concurrency, and rollback (database.py)."""

import sqlite3
import threading
from pathlib import Path

import pytest

import config
import database


def test_database_init_idempotent_seeding_and_exact_paise_storage(tmp_path: Path) -> None:
    db_path = tmp_path / "shopkart.db"
    orders_before = config.ORDERS_FILE.read_bytes()

    first = database.init_database(db_path)
    assert first["inserted_orders"] == 14
    assert first["total_orders"] == 14

    # Verify exact integer paise storage for all four refund boundaries
    assert database.get_order_by_id("ORD-1001", db_path=db_path)["amount_paise"] == 199900
    assert database.get_order_by_id("ORD-1002", db_path=db_path)["amount_paise"] == 200000
    assert database.get_order_by_id("ORD-1003", db_path=db_path)["amount_paise"] == 200100
    assert database.get_order_by_id("ORD-1004", db_path=db_path)["amount_paise"] == 349900

    # Verify internal customer_id omitted by default, available only when requested
    assert "customer_id" not in database.get_order_by_id("ORD-1001", db_path=db_path)
    assert database.get_order_by_id("ORD-1001", include_internal=True, db_path=db_path)["customer_id"] == "CUST-501"

    # Record a simulated refund on ORD-1001, then re-run init_database
    req, created = database.get_or_create_refund_request(
        thread_id="thread-seed-check",
        order_id="ORD-1001",
        verified_amount_paise=199900,
        eligibility_outcome="auto_eligible",
        approval_required=False,
        request_status="processing_ready",
        db_path=db_path,
    )
    assert created is True
    tx = database.record_simulated_refund_transaction(
        request_id=req["request_id"],
        order_id="ORD-1001",
        verified_amount_paise=199900,
        processing_mode="automatic",
        db_path=db_path,
    )
    assert tx["success"] is True

    # Repeated init must NOT duplicate rows and must NOT overwrite completed refund status
    second = database.init_database(db_path)
    assert second["inserted_orders"] == 0
    assert second["total_orders"] == 14
    assert database.get_order_by_id("ORD-1001", db_path=db_path)["refund_status"] == "processed"
    assert config.ORDERS_FILE.read_bytes() == orders_before


def test_foreign_key_constraints_enforced(tmp_path: Path) -> None:
    db_path = tmp_path / "fk_test.db"
    database.init_database(db_path)

    conn = database.get_connection(db_path)
    try:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO refund_requests (
                    request_id, thread_id, order_id, verified_amount_paise,
                    eligibility_outcome, approval_required, request_status, created_at, updated_at
                ) VALUES ('REQ-BAD', 'thread-bad', 'ORD-NONEXISTENT', 10000, 'auto', 0, 'processing_ready', '2026-12-10', '2026-12-10')
                """
            )
    finally:
        conn.close()


def test_transaction_rollback_leaves_no_partial_updates(tmp_path: Path) -> None:
    db_path = tmp_path / "rollback.db"
    database.init_database(db_path)

    req, _ = database.get_or_create_refund_request(
        thread_id="thread-rollback",
        order_id="ORD-1001",
        verified_amount_paise=199900,
        eligibility_outcome="auto_eligible",
        approval_required=False,
        request_status="processing_ready",
        db_path=db_path,
    )

    failed = database.record_simulated_refund_transaction(
        request_id=req["request_id"],
        order_id="ORD-1001",
        verified_amount_paise=199900,
        processing_mode="automatic",
        db_path=db_path,
        _fail_after_refund_insert=True,
    )
    assert failed["success"] is False
    assert failed["status"] == "transaction_failed"

    # Full rollback verified: no refund row, order still 'none'/'paid', request still 'processing_ready'
    assert database.get_refund_by_order_id("ORD-1001", db_path=db_path) is None
    order_after = database.get_order_by_id("ORD-1001", db_path=db_path)
    assert order_after["refund_status"] == "none"
    assert order_after["payment_status"] == "paid"
    req_after = database.get_refund_request_by_id(req["request_id"], db_path=db_path)
    assert req_after["request_status"] == "processing_ready"


def test_duplicate_and_concurrent_refund_protection(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent.db"
    database.init_database(db_path)

    req1, _ = database.get_or_create_refund_request(
        thread_id="thread-c1",
        order_id="ORD-1002",
        verified_amount_paise=200000,
        eligibility_outcome="auto_eligible",
        approval_required=False,
        request_status="processing_ready",
        db_path=db_path,
    )
    req2, _ = database.get_or_create_refund_request(
        thread_id="thread-c2",
        order_id="ORD-1002",
        verified_amount_paise=200000,
        eligibility_outcome="auto_eligible",
        approval_required=False,
        request_status="processing_ready",
        db_path=db_path,
    )

    results: list[dict] = []
    barrier = threading.Barrier(2)

    def worker(req_id: str) -> None:
        barrier.wait()
        res = database.record_simulated_refund_transaction(
            request_id=req_id,
            order_id="ORD-1002",
            verified_amount_paise=200000,
            processing_mode="automatic",
            db_path=db_path,
        )
        results.append(res)

    t1 = threading.Thread(target=worker, args=(req1["request_id"],))
    t2 = threading.Thread(target=worker, args=(req2["request_id"],))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    successes = [r for r in results if r["success"]]
    blocked = [r for r in results if not r["success"]]
    assert len(successes) == 1
    assert len(blocked) == 1
    assert blocked[0]["status"] == "duplicate_refund_blocked"

    # Crash-recovery idempotency: retrying the SAME completed request recognizes it cleanly
    winning_req_id = successes[0]["transaction"]["request_id"]
    retry_same = database.record_simulated_refund_transaction(
        request_id=winning_req_id,
        order_id="ORD-1002",
        verified_amount_paise=200000,
        processing_mode="automatic",
        db_path=db_path,
    )
    assert retry_same["success"] is True
    assert retry_same["status"] == "already_completed_for_request"
    assert retry_same["transaction"]["transaction_id"] == successes[0]["transaction"]["transaction_id"]
