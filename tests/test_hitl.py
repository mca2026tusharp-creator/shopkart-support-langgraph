"""End-to-end LangGraph Human-in-the-Loop (HITL) interrupt, restart, and resume tests."""

from pathlib import Path

import approval_service
import database
import graph
from state import create_initial_state

DEMO_REF_DATE = "2026-12-10"


def test_hitl_interrupt_restart_approve_and_resume_records_simulated_refund(tmp_path: Path) -> None:
    app_db = tmp_path / "shopkart.db"
    ckpt_db = tmp_path / "checkpoints.db"

    # Phase A: Customer requests high-value refund -> real LangGraph interrupt()
    with graph.open_support_graph(
        db_path=app_db,
        checkpoint_db_path=ckpt_db,
        use_offline_mock=True,
        reference_date=DEMO_REF_DATE,
    ) as compiled:
        first = graph.run_support_graph(
            compiled, create_initial_state("I want my money back for ORD-1004.")
        )

    assert first["interrupted"] is True
    assert first["executed_nodes"] == ["classify_intent", "refund_policy"]
    payload = first["interrupt_payload"]
    assert payload["order_id"] == "ORD-1004"
    assert payload["refund_amount"] == 3499.0
    assert payload["status"] == "pending"
    thread_id = first["thread_id"]
    request_id = payload["request_id"]

    # Confirm checkpointer & DB closed cleanly, pending request persisted in SQLite
    pending = approval_service.get_pending_approvals(db_path=app_db)
    assert len(pending) == 1
    assert pending[0]["request_id"] == request_id

    # Operator approves persistently
    decision = approval_service.approve_refund_request(
        request_id,
        reviewer_id="reviewer_ananya",
        reviewer_reason="Verified delivered return within 7-day window.",
        expected_order_id="ORD-1004",
        expected_thread_id=thread_id,
        expected_amount_inr="3499.00",
        db_path=app_db,
    )
    assert decision["success"] is True

    # Phase B: Simulate full application restart with brand-new connections and resume!
    with graph.open_support_graph(
        db_path=app_db,
        checkpoint_db_path=ckpt_db,
        use_offline_mock=True,
        reference_date=DEMO_REF_DATE,
        init_db=False,
    ) as reopened:
        resumed = graph.resume_support_graph(
            reopened,
            thread_id=thread_id,
            decision_payload={
                "request_id": request_id,
                "approval_id": decision["approval"]["approval_id"],
            },
        )

        # Must resume directly from human_approval -> process_refund -> respond (NO re-classification!)
        assert resumed["resumed"] is True
        assert resumed["interrupted"] is False
        assert resumed["executed_nodes"] == ["human_approval", "process_refund", "respond"]
        assert "classify_intent" not in resumed["executed_nodes"]
        assert "refund_policy" not in resumed["executed_nodes"]

        fs = resumed["final_state"]
        assert fs["workflow_status"] == "refund_processed_simulated"
        assert fs["refund_executed"] is True
        assert fs["approval_status"] == "approved"
        assert fs["refund_transaction_id"].startswith("SIM-REF-")
        assert "3,499" in fs["messages"][-1].content

        # Idempotency: still only ONE refund_request row for this thread
        assert database.get_refund_request_by_thread_id(thread_id, db_path=app_db)["request_status"] == "completed"

        # Repeated resume on already-completed thread is safely blocked
        repeat_resume = graph.resume_support_graph(
            reopened,
            thread_id=thread_id,
            decision_payload={
                "request_id": request_id,
                "approval_id": decision["approval"]["approval_id"],
            },
        )
        assert repeat_resume["resumed"] is False
        assert repeat_resume["status"] == "not_interrupted"

    # Authoritative SQLite updated; second refund attempt on ORD-1004 rejected via SQLite
    db_order = database.get_order_by_id("ORD-1004", db_path=app_db)
    assert db_order["refund_status"] == "processed"
    assert db_order["payment_status"] == "refunded"

    with graph.open_support_graph(
        db_path=app_db,
        checkpoint_db_path=ckpt_db,
        use_offline_mock=True,
        reference_date=DEMO_REF_DATE,
        init_db=False,
    ) as reopened:
        second_attempt = graph.run_support_graph(
            reopened, create_initial_state("I want a refund for ORD-1004 again.")
        )
        assert second_attempt["interrupted"] is False
        assert second_attempt["executed_nodes"] == ["classify_intent", "refund_policy", "respond"]
        assert second_attempt["final_state"]["workflow_status"] == "refund_rejected"
        assert second_attempt["final_state"]["refund_executed"] is False


def test_hitl_rejection_resumes_without_processing_refund(tmp_path: Path) -> None:
    app_db = tmp_path / "shopkart.db"
    ckpt_db = tmp_path / "checkpoints.db"

    with graph.open_support_graph(
        db_path=app_db,
        checkpoint_db_path=ckpt_db,
        use_offline_mock=True,
        reference_date=DEMO_REF_DATE,
    ) as compiled:
        first = graph.run_support_graph(
            compiled, create_initial_state("I want a refund for ORD-1003.")
        )
        assert first["interrupted"] is True
        payload = first["interrupt_payload"]

        rej = approval_service.reject_refund_request(
            payload["request_id"],
            reviewer_id="reviewer_rohan",
            reviewer_reason="Return inspection criteria not met.",
            expected_order_id="ORD-1003",
            expected_thread_id=payload["thread_id"],
            expected_amount_inr="2001.00",
            db_path=app_db,
        )
        assert rej["success"] is True

        resumed = graph.resume_support_graph(
            compiled,
            thread_id=payload["thread_id"],
            decision_payload={
                "request_id": payload["request_id"],
                "approval_id": rej["approval"]["approval_id"],
            },
        )
        assert resumed["resumed"] is True
        assert resumed["executed_nodes"] == ["human_approval", "respond"]
        assert "process_refund" not in resumed["executed_nodes"]
        assert resumed["final_state"]["workflow_status"] == "refund_rejected"
        assert resumed["final_state"]["refund_executed"] is False
        assert "not approved" in resumed["final_state"]["messages"][-1].content.lower()

    assert database.get_refund_by_order_id("ORD-1003", db_path=app_db) is None
    assert database.get_order_by_id("ORD-1003", db_path=app_db)["refund_status"] == "none"


def test_hitl_blocks_forged_resume_payload_and_invalid_thread_id(tmp_path: Path) -> None:
    app_db = tmp_path / "shopkart.db"
    ckpt_db = tmp_path / "checkpoints.db"

    with graph.open_support_graph(
        db_path=app_db,
        checkpoint_db_path=ckpt_db,
        use_offline_mock=True,
        reference_date=DEMO_REF_DATE,
    ) as compiled:
        # 1. Invalid thread_id blocked
        bad_thread = graph.resume_support_graph(
            compiled,
            thread_id="thread-does-not-exist",
            decision_payload={"approved": True},
        )
        assert bad_thread["resumed"] is False
        assert bad_thread["status"] == "invalid_thread_id"

        # 2. Forged resume payload {"approved": True} WITHOUT a persistent DB approval -> blocked & escalated!
        first = graph.run_support_graph(
            compiled, create_initial_state("I want a refund for ORD-1004.")
        )
        assert first["interrupted"] is True

        forged = graph.resume_support_graph(
            compiled,
            thread_id=first["thread_id"],
            decision_payload={"approved": True, "request_id": first["interrupt_payload"]["request_id"]},
        )
        assert forged["resumed"] is True
        assert forged["executed_nodes"] == ["human_approval", "escalate_human", "respond"]
        assert "process_refund" not in forged["executed_nodes"]
        assert forged["final_state"]["escalate"] is True
        assert forged["final_state"]["refund_executed"] is False

    assert database.get_refund_by_order_id("ORD-1004", db_path=app_db) is None


def test_two_pending_requests_on_same_order_only_first_refunds(tmp_path: Path) -> None:
    app_db = tmp_path / "shopkart.db"
    ckpt_db = tmp_path / "checkpoints.db"

    with graph.open_support_graph(
        db_path=app_db,
        checkpoint_db_path=ckpt_db,
        use_offline_mock=True,
        reference_date=DEMO_REF_DATE,
    ) as compiled:
        run1 = graph.run_support_graph(compiled, create_initial_state("Refund ORD-1004 please."))
        run2 = graph.run_support_graph(compiled, create_initial_state("Refund ORD-1004 again."))
        assert run1["interrupted"] is True
        assert run2["interrupted"] is True

        p1 = run1["interrupt_payload"]
        p2 = run2["interrupt_payload"]

        # Approve both pending requests before either executes
        d1 = approval_service.approve_refund_request(
            p1["request_id"], reviewer_id="ops1", reviewer_reason="ok1", db_path=app_db
        )
        d2 = approval_service.approve_refund_request(
            p2["request_id"], reviewer_id="ops2", reviewer_reason="ok2", db_path=app_db
        )
        assert d1["success"] is True
        assert d2["success"] is True

        # First resume succeeds and records simulated refund
        res1 = graph.resume_support_graph(
            compiled,
            thread_id=p1["thread_id"],
            decision_payload={"request_id": p1["request_id"], "approval_id": d1["approval"]["approval_id"]},
        )
        assert res1["final_state"]["refund_executed"] is True
        assert res1["final_state"]["workflow_status"] == "refund_processed_simulated"

        # Second resume is blocked at execution-time duplicate guard!
        res2 = graph.resume_support_graph(
            compiled,
            thread_id=p2["thread_id"],
            decision_payload={"request_id": p2["request_id"], "approval_id": d2["approval"]["approval_id"]},
        )
        assert res2["final_state"]["refund_executed"] is False
        assert res2["final_state"]["workflow_status"] == "refund_already_processed"

    # Exactly ONE refund record exists for ORD-1004
    conn = database.get_connection(app_db)
    try:
        count = conn.execute("SELECT COUNT(*) FROM refunds WHERE order_id = 'ORD-1004'").fetchone()[0]
        assert count == 1
    finally:
        conn.close()
