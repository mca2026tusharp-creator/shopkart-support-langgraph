"""Deterministic unit tests for UI helpers, Graphviz export, and Streamlit AppTest."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import analytics
import approval_service
import config
import database
import ui_helpers


def test_formatting_and_deduplication_helpers() -> None:
    label, color = ui_helpers.format_status_label("pending_human_approval")
    assert label == "Pending Human Approval"
    assert color == "#D97706"

    assert ui_helpers.format_inr_currency(3499) == "INR 3,499.00"
    assert ui_helpers.is_duplicate_submission("sub-1", "sub-1") is True
    assert ui_helpers.is_duplicate_submission("sub-1", "sub-2") is False
    assert ui_helpers.is_duplicate_submission(None, "sub-1") is False


def test_graphviz_and_mermaid_generated_from_compiled_graph(tmp_path: Path) -> None:
    app_db = tmp_path / "g_app.db"
    ckpt_db = tmp_path / "g_ckpt.db"

    visuals = ui_helpers.get_compiled_graph_visuals(
        db_path=app_db,
        checkpoint_db_path=ckpt_db,
        executed_nodes=["classify_intent", "refund_policy"],
        interrupted_node="human_approval",
    )

    dot = visuals["dot"]
    for node_name in (
        "classify_intent",
        "order_status",
        "refund_policy",
        "product_rag",
        "other_help_menu",
        "human_approval",
        "process_refund",
        "escalate_human",
        "respond",
    ):
        assert node_name in dot
    assert "START" in dot
    assert "END" in dot
    assert "(PAUSED)" in dot
    assert "classify_intent" in visuals["mermaid"]


def test_customer_reviewer_separation_recovery_and_audit_views(tmp_path: Path) -> None:
    app_db = tmp_path / "ui_app.db"
    ckpt_db = tmp_path / "ui_ckpt.db"
    database.init_database(app_db)

    # 1. Customer submits high-value refund -> interrupted (cannot self-approve)
    cust_res = ui_helpers.submit_customer_query(
        "I want a refund for ORD-1004.",
        use_offline_mock=True,
        db_path=app_db,
        checkpoint_db_path=ckpt_db,
    )
    assert cust_res["ok"] is True
    assert cust_res["interrupted"] is True
    assert cust_res["workflow_status"] == "pending_human_approval"
    req_id = cust_res["refund_request_id"]
    thread_id = cust_res["thread_id"]

    # 2. Simulate operator decision saved BEFORE graph resume (recovery scenario)
    appr = approval_service.approve_refund_request(
        req_id,
        reviewer_id="ops_recovery_tester",
        reviewer_reason="Verified high-value order",
        expected_order_id="ORD-1004",
        expected_thread_id=thread_id,
        expected_amount_inr="3499.00",
        db_path=app_db,
    )
    assert appr["success"] is True

    needing = ui_helpers.fetch_decided_requests_needing_resume(
        db_path=app_db, checkpoint_db_path=ckpt_db
    )
    assert len(needing) == 1
    assert needing[0]["request_id"] == req_id

    # Recover resume WITHOUT creating a duplicate approval record
    recovered = ui_helpers.recover_interrupted_workflow_resume(
        request_id=req_id,
        thread_id=thread_id,
        approval_id=appr["approval"]["approval_id"],
        use_offline_mock=True,
        db_path=app_db,
        checkpoint_db_path=ckpt_db,
    )
    assert recovered["ok"] is True
    assert recovered["refund_executed"] is True
    assert len(ui_helpers.fetch_approvals_for_audit(db_path=app_db)) == 1

    # Customer page can fetch the actual final outcome
    latest = ui_helpers.fetch_latest_thread_outcome(
        thread_id, db_path=app_db, checkpoint_db_path=ckpt_db
    )
    assert latest is not None
    assert latest["interrupted"] is False
    assert latest["workflow_status"] == "refund_processed_simulated"

    # Audit views omit internal customer_id and clearly distinguish prototype refund vs seed
    orders_audit = ui_helpers.fetch_orders_for_audit(db_path=app_db)
    assert all("customer_id" not in row for row in orders_audit)
    ord_1004 = next(r for r in orders_audit if r["order_id"] == "ORD-1004")
    assert ord_1004["record_origin"].startswith("Prototype Refund (SIM-REF-")

    # Actual activity summary is completely separate from modeled Case Study 33 traffic
    actual = ui_helpers.fetch_actual_activity_summary(db_path=app_db)
    modeled = analytics.calculate_traffic_analysis()
    assert actual["simulated_refunds"] == 1
    assert modeled["daily_chats"] == 10_000


def test_safe_demo_reset_blocks_unsafe_paths_and_resets_isolated_dbs(tmp_path: Path) -> None:
    app_db = tmp_path / "shopkart_demo.db"
    ckpt_db = tmp_path / "shopkart_demo_checkpoints.db"
    database.init_database(app_db)

    # Strictly refuses ordinary application database even inside config.DATA_DIR
    with pytest.raises(ValueError):
        ui_helpers.reset_demo_databases(config.APP_DB_PATH, config.CHECKPOINT_DB_PATH)

    # Strictly refuses unwhitelisted temp path or non-.db files
    with pytest.raises(ValueError):
        ui_helpers.reset_demo_databases(app_db, ckpt_db)
    with pytest.raises(ValueError):
        ui_helpers.reset_demo_databases(
            tmp_path / "not_a_db.txt",
            ckpt_db,
            allowed_pairs={(tmp_path / "not_a_db.txt", ckpt_db)},
        )

    info = ui_helpers.reset_demo_databases(
        app_db, ckpt_db, allowed_pairs={(app_db, ckpt_db)}
    )
    assert info["reset"] is True
    assert info["seeded_orders"] == 14


def test_streamlit_apptest_navigation_and_rerun_safety(monkeypatch, tmp_path: Path) -> None:
    app_db = tmp_path / "st_app.db"
    ckpt_db = tmp_path / "st_ckpt.db"
    monkeypatch.setenv("SHOPKART_APP_DB", str(app_db))
    monkeypatch.setenv("SHOPKART_CKPT_DB", str(ckpt_db))

    at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # Switch explicitly to Offline demonstration mode (zero live Gemini calls)
    at.sidebar.radio(key="execution_mode").set_value("Offline demonstration").run()
    assert not at.exception

    # Submit automatic INR 2,000 refund (ORD-1002) via chat_input
    at.chat_input[0].set_value("I want a refund for ORD-1002.").run()
    assert not at.exception
    assert len(ui_helpers.fetch_simulated_refunds_for_audit(db_path=app_db)) == 1

    # Ordinary Streamlit rerun must NOT duplicate the transaction
    at.run()
    assert not at.exception
    assert len(ui_helpers.fetch_simulated_refunds_for_audit(db_path=app_db)) == 1

    # Navigate across all remaining views with zero exceptions
    for view in (
        "Human Approval Desk",
        "Graph Explorer",
        "Traffic & Cost Analytics",
        "Audit Records",
    ):
        at.sidebar.radio(key="nav_page").set_value(view).run()
        assert not at.exception
