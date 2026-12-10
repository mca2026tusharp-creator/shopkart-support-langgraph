"""Console demonstration of ShopKart Human-in-the-Loop (HITL) approval workflow.

Uses an isolated temporary SQLite database and checkpointer so it never modifies
data/orders.json or pollutes persistent demo databases. Clearly separates customer
chat submission from operator reviewer inspection and approval/rejection.

Run offline (default, zero API quota):
    .venv/bin/python demo_hitl.py
"""

import tempfile
from pathlib import Path

import approval_service
import database
import graph
import nodes
from state import create_initial_state

DEMO_REFERENCE_DATE = "2026-12-10"


def run_hitl_demo(*, use_offline_mock: bool = True) -> None:
    """Demonstrate customer submission, LangGraph interrupt, operator approval/rejection, and resume."""
    with tempfile.TemporaryDirectory(prefix="shopkart_hitl_demo_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        app_db = tmp_path / "demo_shopkart.db"
        ckpt_db = tmp_path / "demo_checkpoints.db"

        init_info = database.init_database(app_db)
        print(f"Initialized isolated demo SQLite DB ({init_info['total_orders']} fictional orders).")

        # --- Demo A: High-value refund (ORD-1004, INR 3,499) -> Interrupt -> Approve -> Resume ---
        print("\n=== Demo A: High-Value Refund (ORD-1004, INR 3,499) — Approved ===")
        with graph.open_support_graph(
            db_path=app_db,
            checkpoint_db_path=ckpt_db,
            use_offline_mock=use_offline_mock,
            reference_date=DEMO_REFERENCE_DATE,
        ) as compiled:
            customer_query = "I want my money back for ORD-1004."
            print(f"[Customer] {customer_query}")
            first_run = graph.run_support_graph(compiled, create_initial_state(customer_query))
            print(nodes.format_trace_for_console(first_run["stream_trace"]))
            assert first_run["interrupted"] is True
            payload = first_run["interrupt_payload"]
            print(f"[System -> Customer] {payload['customer_message']}")

        # Close and reopen connections to demonstrate persistent checkpoint survival across restart
        print("\n[Operator] Inspecting pending approvals after simulated restart...")
        pending = approval_service.get_pending_approvals(db_path=app_db)
        for item in pending:
            print(
                f"  Pending: {item['request_id']} | order={item['order_id']} | "
                f"amount=INR {item['verified_amount_inr']} | thread={item['thread_id']}"
            )

        decision = approval_service.approve_refund_request(
            payload["request_id"],
            reviewer_id="ops_reviewer_01",
            reviewer_reason="Verified delivery within 7-day return window.",
            expected_order_id=payload["order_id"],
            expected_thread_id=payload["thread_id"],
            expected_amount_inr=payload["refund_amount_inr"],
            db_path=app_db,
        )
        print(f"[Operator] {decision['reason']}")

        with graph.open_support_graph(
            db_path=app_db,
            checkpoint_db_path=ckpt_db,
            use_offline_mock=use_offline_mock,
            reference_date=DEMO_REFERENCE_DATE,
            init_db=False,
        ) as reopened:
            resumed = graph.resume_support_graph(
                reopened,
                thread_id=payload["thread_id"],
                decision_payload={
                    "request_id": payload["request_id"],
                    "approval_id": decision["approval"]["approval_id"],
                },
            )
            print(nodes.format_trace_for_console(resumed["stream_trace"]))
            print(f"[System -> Customer] {resumed['final_state']['messages'][-1].content}")

        order_after = database.get_order_by_id("ORD-1004", db_path=app_db)
        refund_row = database.get_refund_by_order_id("ORD-1004", db_path=app_db)
        print(
            f"[DB Verification] ORD-1004 refund_status={order_after['refund_status']}, "
            f"payment_status={order_after['payment_status']}, "
            f"tx={refund_row['transaction_id']} (simulated={refund_row['is_simulated']})"
        )

        # --- Demo B: High-value refund (ORD-1003, INR 2,001) -> Interrupt -> Reject -> Resume ---
        print("\n=== Demo B: High-Value Refund (ORD-1003, INR 2,001) — Rejected ===")
        with graph.open_support_graph(
            db_path=app_db,
            checkpoint_db_path=ckpt_db,
            use_offline_mock=use_offline_mock,
            reference_date=DEMO_REFERENCE_DATE,
            init_db=False,
        ) as compiled:
            query_b = "I want a refund for ORD-1003."
            print(f"[Customer] {query_b}")
            run_b = graph.run_support_graph(compiled, create_initial_state(query_b))
            print(nodes.format_trace_for_console(run_b["stream_trace"]))
            payload_b = run_b["interrupt_payload"]

            rej = approval_service.reject_refund_request(
                payload_b["request_id"],
                reviewer_id="ops_reviewer_01",
                reviewer_reason="Item packaging verification failed during review.",
                expected_order_id=payload_b["order_id"],
                expected_thread_id=payload_b["thread_id"],
                expected_amount_inr=payload_b["refund_amount_inr"],
                db_path=app_db,
            )
            print(f"[Operator] {rej['reason']}")

            resumed_b = graph.resume_support_graph(
                compiled,
                thread_id=payload_b["thread_id"],
                decision_payload={
                    "request_id": payload_b["request_id"],
                    "approval_id": rej["approval"]["approval_id"],
                },
            )
            print(nodes.format_trace_for_console(resumed_b["stream_trace"]))
            print(f"[System -> Customer] {resumed_b['final_state']['messages'][-1].content}")

        order_b_after = database.get_order_by_id("ORD-1003", db_path=app_db)
        refund_b_row = database.get_refund_by_order_id("ORD-1003", db_path=app_db)
        print(
            f"[DB Verification] ORD-1003 refund_status={order_b_after['refund_status']}, "
            f"refund_record={refund_b_row}"
        )


if __name__ == "__main__":
    run_hitl_demo(use_offline_mock=True)
