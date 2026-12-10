"""Presentation-layer helpers for the ShopKart Streamlit application (Phase 6).

Keeps UI data loading, Graphviz diagram generation from the compiled StateGraph,
workflow invocation wrappers, and safe demo-DB reset cleanly separated from app.py
and strictly reusing existing backend modules without duplicating business rules.
"""

import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

import approval_service
import config
import database
import graph
from state import create_initial_state

DEMO_REFERENCE_DATE: str = "2026-12-10"

QUICK_DEMO_QUERIES: tuple[str, ...] = (
    "Where is my order ORD-1001?",
    "I want a refund for ORD-1002.",
    "I want a refund for ORD-1004.",
    "What warranty does the PulseFit Smartwatch S3 have?",
    "I want to speak to a human about my complaint.",
    "Something is wrong.",
    "What can you help me with?",
)

NODE_RESPONSIBILITIES: list[dict[str, str]] = [
    {
        "Node": "classify_intent",
        "Category": "Mandatory",
        "Responsibility": "Runs Gemini structured intent classification, resets per-request financial state, and enforces < 0.7 / complaint / failure escalation.",
    },
    {
        "Node": "order_status",
        "Category": "Mandatory",
        "Responsibility": "Validates customer-provided order ID and queries authoritative SQLite order records (omitting internal customer_id).",
    },
    {
        "Node": "refund_policy",
        "Category": "Mandatory",
        "Responsibility": "Retrieves refund policy sections (always including POL-07), handles policy info queries, and runs exact Decimal eligibility checks.",
    },
    {
        "Node": "product_rag",
        "Category": "Supporting",
        "Responsibility": "Performs local lexical TF-IDF product retrieval and grounded Gemini generation with source-ID validation.",
    },
    {
        "Node": "other_help_menu",
        "Category": "Supporting",
        "Responsibility": "Returns a concise static ShopKart support menu without making an unnecessary LLM call.",
    },
    {
        "Node": "human_approval",
        "Category": "Mandatory",
        "Responsibility": "Idempotently records pending refund request, suspends via LangGraph interrupt(), and validates persistent operator decisions on resume.",
    },
    {
        "Node": "process_refund",
        "Category": "Mandatory",
        "Responsibility": "Independently re-validates order, eligibility, exact paise amount, and persistent approval before recording an atomic simulated refund.",
    },
    {
        "Node": "escalate_human",
        "Category": "Mandatory",
        "Responsibility": "Marks escalate=True and constructs a structured, credential-free human handoff summary.",
    },
    {
        "Node": "respond",
        "Category": "Mandatory",
        "Responsibility": "Single terminal node appending exactly one verified customer-facing AIMessage before END.",
    },
]

STATUS_DISPLAY_META: dict[str, tuple[str, str]] = {
    "order_status_provided": ("Order Verified", "#16A34A"),
    "product_answered": ("Product Answered (Grounded)", "#16A34A"),
    "policy_info_provided": ("Policy Info Provided", "#2563EB"),
    "help_menu_provided": ("Help Menu Provided", "#2563EB"),
    "refund_processed_simulated": ("Simulated Refund Recorded", "#16A34A"),
    "pending_human_approval": ("Pending Human Approval", "#D97706"),
    "approval_verified": ("Approval Verified", "#16A34A"),
    "clarification_required": ("Clarification Needed", "#D97706"),
    "order_not_found": ("Order Not Found", "#D97706"),
    "product_not_found": ("Product Not Found", "#D97706"),
    "refund_rejected": ("Refund Rejected", "#DC2626"),
    "refund_already_processed": ("Already Refunded", "#D97706"),
    "refund_processing_failed": ("Processing Failed", "#DC2626"),
    "escalated_to_human": ("Escalated to Human", "#DC2626"),
}


def is_google_api_key_configured() -> bool:
    """Return True if GOOGLE_API_KEY is non-empty without ever exposing its value."""
    load_dotenv(dotenv_path=config.BASE_DIR / ".env", override=False)
    return bool(os.getenv("GOOGLE_API_KEY", "").strip())


def format_status_label(workflow_status: str) -> tuple[str, str]:
    """Return a clean human-readable label and hex color for a workflow status."""
    return STATUS_DISPLAY_META.get(
        workflow_status,
        (workflow_status.replace("_", " ").title() if workflow_status else "Ready", "#0F172A"),
    )


def format_inr_currency(amount: Any) -> str:
    """Format a numeric INR value consistently with two decimal places."""
    return f"INR {float(amount):,.2f}"


def is_duplicate_submission(
    last_token: Optional[str],
    current_token: Optional[str],
) -> bool:
    """Return True if a rerun is attempting to replay the exact same submission token."""
    return bool(last_token and current_token and last_token == current_token)


def build_graphviz_dot_from_graph(
    compiled_graph: Any,
    *,
    executed_nodes: Optional[list[str]] = None,
    interrupted_node: Optional[str] = None,
) -> str:
    """Generate a Graphviz DOT definition directly from the actual compiled StateGraph.

    Highlights executed nodes in Royal Blue (#2563EB), terminal respond in Success Green
    (#16A34A) when executed, and a currently interrupted node in Pending Amber (#D97706).
    """
    drawable = compiled_graph.get_graph()
    executed_set = set(executed_nodes or [])

    lines: list[str] = [
        "digraph ShopKartSupportGraph {",
        '    rankdir=TB;',
        '    bgcolor="#FFFFFF";',
        '    node [fontname="Helvetica", fontsize=11, style="filled,rounded", shape=box, margin="0.16,0.08"];',
        '    edge [fontname="Helvetica", fontsize=9, color="#475569"];',
    ]

    for node_id in drawable.nodes.keys():
        if node_id == "__start__":
            lines.append(
                '    "__start__" [label="START", shape=oval, fillcolor="#0F172A", fontcolor="#FFFFFF", color="#0F172A"];'
            )
        elif node_id == "__end__":
            lines.append(
                '    "__end__" [label="END", shape=oval, fillcolor="#0F172A", fontcolor="#FFFFFF", color="#0F172A"];'
            )
        elif interrupted_node and node_id == interrupted_node:
            lines.append(
                f'    "{node_id}" [label="{node_id}\\n(PAUSED)", fillcolor="#FEF3C7", color="#D97706", penwidth=2.2, fontcolor="#92400E"];'
            )
        elif node_id in executed_set:
            if node_id == "respond":
                lines.append(
                    f'    "{node_id}" [label="{node_id}", fillcolor="#DCFCE7", color="#16A34A", penwidth=2.0, fontcolor="#14532D"];'
                )
            elif node_id == "escalate_human":
                lines.append(
                    f'    "{node_id}" [label="{node_id}", fillcolor="#FEE2E2", color="#DC2626", penwidth=2.0, fontcolor="#7F1D1D"];'
                )
            else:
                lines.append(
                    f'    "{node_id}" [label="{node_id}", fillcolor="#DBEAFE", color="#2563EB", penwidth=2.0, fontcolor="#1E3A8A"];'
                )
        else:
            lines.append(
                f'    "{node_id}" [label="{node_id}", fillcolor="#F1F5F9", color="#94A3B8", fontcolor="#0F172A"];'
            )

    for edge in drawable.edges:
        style = "dashed" if edge.conditional else "solid"
        edge_color = "#2563EB" if (edge.source in executed_set and edge.target in executed_set) else "#64748B"
        penwidth = "2.0" if (edge.source in executed_set and edge.target in executed_set) else "1.2"
        lines.append(
            f'    "{edge.source}" -> "{edge.target}" [style={style}, color="{edge_color}", penwidth={penwidth}];'
        )

    lines.append("}")
    return "\n".join(lines)


def get_compiled_graph_visuals(
    *,
    db_path: Path | str = config.APP_DB_PATH,
    checkpoint_db_path: Path | str = config.CHECKPOINT_DB_PATH,
    executed_nodes: Optional[list[str]] = None,
    interrupted_node: Optional[str] = None,
) -> dict[str, str]:
    """Export both Graphviz DOT and LangGraph Mermaid from the actual compiled graph."""
    with graph.open_support_graph(
        db_path=db_path,
        checkpoint_db_path=checkpoint_db_path,
        use_offline_mock=True,
        reference_date=DEMO_REFERENCE_DATE,
    ) as compiled:
        dot_source = build_graphviz_dot_from_graph(
            compiled,
            executed_nodes=executed_nodes,
            interrupted_node=interrupted_node,
        )
        mermaid_source = graph.export_mermaid_diagram(compiled)
    return {"dot": dot_source, "mermaid": mermaid_source}


def submit_customer_query(
    query_text: str,
    *,
    use_offline_mock: bool,
    db_path: Path | str = config.APP_DB_PATH,
    checkpoint_db_path: Path | str = config.CHECKPOINT_DB_PATH,
    reference_date: str = DEMO_REFERENCE_DATE,
    prior_messages: Optional[list[AnyMessage]] = None,
) -> dict[str, Any]:
    """Run one customer query through the actual compiled LangGraph StateGraph.

    Each submission gets a unique thread_id. Financial and approval fields are
    always reset at graph entry by classify_intent_node.
    """
    cleaned = (query_text or "").strip()
    if not cleaned:
        return {
            "ok": False,
            "error": "Please enter a customer support message before submitting.",
        }

    if not use_offline_mock and not is_google_api_key_configured():
        return {
            "ok": False,
            "error": (
                "GOOGLE_API_KEY is not configured in .env. Configure it to use Live Gemini mode, "
                "or explicitly switch to Offline Demonstration mode in the sidebar."
            ),
        }

    initial_state = create_initial_state()
    if prior_messages:
        # Keep brief prior context so order-ID clarifications can resolve cleanly
        initial_state["messages"] = list(prior_messages[-6:])
    initial_state["messages"].append(HumanMessage(content=cleaned))

    try:
        with graph.open_support_graph(
            db_path=db_path,
            checkpoint_db_path=checkpoint_db_path,
            use_offline_mock=use_offline_mock,
            reference_date=reference_date,
        ) as compiled:
            result = graph.run_support_graph(compiled, initial_state)
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Unable to process support request cleanly ({type(exc).__name__}).",
        }

    final_state = result["final_state"]
    if result["interrupted"]:
        payload = result["interrupt_payload"] or {}
        assistant_reply = payload.get(
            "customer_message",
            "Your refund request requires human approval and is currently pending.",
        )
        workflow_status = "pending_human_approval"
    else:
        messages = final_state.get("messages", [])
        ai_msgs = [m for m in messages if isinstance(m, AIMessage)]
        assistant_reply = ai_msgs[-1].content if ai_msgs else str(final_state.get("response_text", ""))
        workflow_status = final_state.get("workflow_status", "completed")

    return {
        "ok": True,
        "mode": "Offline demonstration" if use_offline_mock else "Live Gemini",
        "query": cleaned,
        "thread_id": result["thread_id"],
        "interrupted": result["interrupted"],
        "interrupt_payload": result["interrupt_payload"],
        "assistant_reply": assistant_reply,
        "workflow_status": workflow_status,
        "intent": final_state.get("intent"),
        "confidence": float(final_state.get("confidence", 0.0)),
        "order_id": final_state.get("order_id"),
        "refund_amount": float(final_state.get("refund_amount", 0.0)),
        "approval_status": final_state.get("approval_status", "not_required"),
        "refund_request_id": (
            (result["interrupt_payload"] or {}).get("request_id")
            if result["interrupted"]
            else final_state.get("refund_request_id")
        ),
        "refund_transaction_id": final_state.get("refund_transaction_id"),
        "refund_executed": bool(final_state.get("refund_executed", False)),
        "escalate": bool(final_state.get("escalate", False)),
        "handoff_summary": final_state.get("handoff_summary"),
        "source_ids": list(final_state.get("source_ids", [])),
        "retrieved_documents": list(final_state.get("retrieved_documents", [])),
        "verified_order": final_state.get("verified_order"),
        "executed_nodes": list(result["executed_nodes"]),
        "stream_trace": list(result["stream_trace"]),
    }


def fetch_latest_thread_outcome(
    thread_id: str,
    *,
    db_path: Path | str = config.APP_DB_PATH,
    checkpoint_db_path: Path | str = config.CHECKPOINT_DB_PATH,
) -> Optional[dict[str, Any]]:
    """Read the authoritative latest state of a thread from SQLite + LangGraph checkpoint.

    Allows the Customer Support page to retrieve the final outcome after a reviewer
    approves or rejects a pending request in the Human Approval Desk.
    """
    if not thread_id:
        return None
    try:
        with graph.open_support_graph(
            db_path=db_path,
            checkpoint_db_path=checkpoint_db_path,
            use_offline_mock=True,
            reference_date=DEMO_REFERENCE_DATE,
            init_db=False,
        ) as compiled:
            snapshot = compiled.get_state({"configurable": {"thread_id": thread_id}})
    except Exception:
        return None

    if snapshot is None or not snapshot.values:
        return None

    values = dict(snapshot.values)
    pending_interrupts = getattr(snapshot, "interrupts", ())
    interrupted = bool(pending_interrupts)
    req = database.get_refund_request_by_thread_id(thread_id, db_path=db_path)

    ai_msgs = [m for m in values.get("messages", []) if isinstance(m, AIMessage)]
    latest_ai_reply = ai_msgs[-1].content if ai_msgs else str(values.get("response_text", ""))

    return {
        "thread_id": thread_id,
        "interrupted": interrupted,
        "workflow_status": (
            "pending_human_approval" if interrupted else values.get("workflow_status", "")
        ),
        "approval_status": values.get("approval_status", "not_required"),
        "refund_request_id": req["request_id"] if req else values.get("refund_request_id"),
        "refund_transaction_id": values.get("refund_transaction_id"),
        "refund_executed": bool(values.get("refund_executed", False)),
        "assistant_reply": latest_ai_reply,
        "execution_trace": list(values.get("execution_trace", [])),
    }


def execute_reviewer_decision(
    *,
    request_id: str,
    decision: str,
    reviewer_id: str,
    reviewer_reason: str,
    expected_order_id: str,
    expected_thread_id: str,
    expected_amount_inr: str,
    use_offline_mock: bool = True,
    db_path: Path | str = config.APP_DB_PATH,
    checkpoint_db_path: Path | str = config.CHECKPOINT_DB_PATH,
    reference_date: str = DEMO_REFERENCE_DATE,
) -> dict[str, Any]:
    """Persist an operator decision via approval_service and resume the interrupted graph."""
    if decision == "approved":
        decision_res = approval_service.approve_refund_request(
            request_id,
            reviewer_id=reviewer_id,
            reviewer_reason=reviewer_reason,
            expected_order_id=expected_order_id,
            expected_thread_id=expected_thread_id,
            expected_amount_inr=expected_amount_inr,
            db_path=db_path,
        )
    elif decision == "rejected":
        decision_res = approval_service.reject_refund_request(
            request_id,
            reviewer_id=reviewer_id,
            reviewer_reason=reviewer_reason,
            expected_order_id=expected_order_id,
            expected_thread_id=expected_thread_id,
            expected_amount_inr=expected_amount_inr,
            db_path=db_path,
        )
    else:
        return {
            "ok": False,
            "decision_persisted": False,
            "resumed": False,
            "error": f"Invalid reviewer decision: {decision!r}",
        }

    if not decision_res["success"]:
        return {
            "ok": False,
            "decision_persisted": False,
            "resumed": False,
            "status": decision_res["status"],
            "error": decision_res["reason"],
        }

    approval_id = decision_res["approval"]["approval_id"]
    resume_out = recover_interrupted_workflow_resume(
        request_id=request_id,
        thread_id=expected_thread_id,
        approval_id=approval_id,
        use_offline_mock=use_offline_mock,
        db_path=db_path,
        checkpoint_db_path=checkpoint_db_path,
        reference_date=reference_date,
    )
    return {
        **resume_out,
        "decision_persisted": True,
        "approval_id": approval_id,
        "decision": decision,
    }


def recover_interrupted_workflow_resume(
    *,
    request_id: str,
    thread_id: str,
    approval_id: str,
    use_offline_mock: bool = True,
    db_path: Path | str = config.APP_DB_PATH,
    checkpoint_db_path: Path | str = config.CHECKPOINT_DB_PATH,
    reference_date: str = DEMO_REFERENCE_DATE,
) -> dict[str, Any]:
    """Resume a workflow whose operator decision is already persisted in SQLite.

    Never creates a second approval record — safe for recovering after a temporary
    resume failure.
    """
    try:
        with graph.open_support_graph(
            db_path=db_path,
            checkpoint_db_path=checkpoint_db_path,
            use_offline_mock=use_offline_mock,
            reference_date=reference_date,
            init_db=False,
        ) as compiled:
            resumed = graph.resume_support_graph(
                compiled,
                thread_id=thread_id,
                decision_payload={"request_id": request_id, "approval_id": approval_id},
            )
    except Exception as exc:
        return {
            "ok": False,
            "resumed": False,
            "error": (
                f"Decision was saved ({approval_id}), but resuming thread '{thread_id}' failed: "
                f"{type(exc).__name__}. You can retry resumption safely without duplicating the approval."
            ),
        }

    if not resumed["resumed"]:
        return {
            "ok": False,
            "resumed": False,
            "status": resumed["status"],
            "error": resumed.get("error", "Unable to resume interrupted workflow."),
        }

    fs = resumed["final_state"]
    ai_msgs = [m for m in fs.get("messages", []) if isinstance(m, AIMessage)]
    return {
        "ok": True,
        "resumed": True,
        "thread_id": thread_id,
        "request_id": request_id,
        "approval_id": approval_id,
        "executed_nodes": resumed["executed_nodes"],
        "stream_trace": resumed["stream_trace"],
        "workflow_status": fs.get("workflow_status", ""),
        "refund_executed": bool(fs.get("refund_executed", False)),
        "refund_transaction_id": fs.get("refund_transaction_id"),
        "final_reply": ai_msgs[-1].content if ai_msgs else str(fs.get("response_text", "")),
    }


def fetch_decided_requests_needing_resume(
    *,
    db_path: Path | str = config.APP_DB_PATH,
    checkpoint_db_path: Path | str = config.CHECKPOINT_DB_PATH,
) -> list[dict[str, Any]]:
    """Find requests whose approval/rejection was saved in SQLite but checkpoint is still paused."""
    conn = database.get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT rr.*, a.approval_id, a.decision, a.reviewer_id, a.reviewer_reason, a.decided_at
            FROM refund_requests rr
            JOIN approvals a ON a.request_id = rr.request_id
            WHERE rr.request_status IN ('approved', 'rejected')
              AND a.consumed = 0
            ORDER BY a.decided_at ASC
            """
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        return []

    needing_resume: list[dict[str, Any]] = []
    with graph.open_support_graph(
        db_path=db_path,
        checkpoint_db_path=checkpoint_db_path,
        use_offline_mock=True,
        reference_date=DEMO_REFERENCE_DATE,
        init_db=False,
    ) as compiled:
        for row in rows:
            try:
                snap = compiled.get_state({"configurable": {"thread_id": row["thread_id"]}})
                if snap is not None and getattr(snap, "interrupts", ()):
                    needing_resume.append(
                        {
                            "request_id": row["request_id"],
                            "thread_id": row["thread_id"],
                            "order_id": row["order_id"],
                            "verified_amount_inr": f"{database.paise_to_decimal(int(row['verified_amount_paise'])):.2f}",
                            "approval_id": row["approval_id"],
                            "decision": row["decision"],
                            "reviewer_id": row["reviewer_id"],
                            "decided_at": row["decided_at"],
                        }
                    )
            except Exception:
                continue
    return needing_resume


def fetch_orders_for_audit(db_path: Path | str = config.APP_DB_PATH) -> list[dict[str, Any]]:
    """Fetch orders from SQLite without internal customer_id, marking seed vs simulated refunds."""
    conn = database.get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT
                o.order_id,
                o.product_id,
                o.product_name,
                o.amount_paise,
                o.order_status,
                o.payment_status,
                o.order_date,
                o.delivery_date,
                o.refund_status,
                r.transaction_id AS simulated_tx_id
            FROM orders o
            LEFT JOIN refunds r ON r.order_id = o.order_id
            ORDER BY o.order_id ASC
            """
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            if row["simulated_tx_id"]:
                origin = f"Prototype Refund ({row['simulated_tx_id']})"
            elif row["refund_status"] == "processed":
                origin = "Seed Record (Pre-Refunded)"
            else:
                origin = "Seed Record"
            results.append(
                {
                    "order_id": row["order_id"],
                    "product_id": row["product_id"],
                    "product_name": row["product_name"],
                    "amount_inr": f"{database.paise_to_decimal(int(row['amount_paise'])):.2f}",
                    "order_status": row["order_status"],
                    "payment_status": row["payment_status"],
                    "order_date": row["order_date"],
                    "delivery_date": row["delivery_date"] or "-",
                    "refund_status": row["refund_status"],
                    "record_origin": origin,
                }
            )
        return results
    finally:
        conn.close()


def fetch_refund_requests_for_audit(
    db_path: Path | str = config.APP_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch all refund_requests records from SQLite."""
    conn = database.get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM refund_requests ORDER BY created_at DESC"
        ).fetchall()
        return [database._row_to_request_dict(r) for r in rows]
    finally:
        conn.close()


def fetch_approvals_for_audit(
    db_path: Path | str = config.APP_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch all reviewer approval/rejection decisions joined with order info."""
    conn = database.get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT a.*, rr.order_id, rr.thread_id, rr.verified_amount_paise
            FROM approvals a
            JOIN refund_requests rr ON rr.request_id = a.request_id
            ORDER BY a.decided_at DESC
            """
        ).fetchall()
        return [
            {
                "approval_id": r["approval_id"],
                "request_id": r["request_id"],
                "order_id": r["order_id"],
                "thread_id": r["thread_id"],
                "amount_inr": f"{database.paise_to_decimal(int(r['verified_amount_paise'])):.2f}",
                "decision": r["decision"],
                "reviewer_id": r["reviewer_id"],
                "reviewer_reason": r["reviewer_reason"],
                "consumed": bool(r["consumed"]),
                "decided_at": r["decided_at"],
            }
            for r in rows
        ]
    finally:
        conn.close()


def fetch_simulated_refunds_for_audit(
    db_path: Path | str = config.APP_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch all prototype simulated refund transactions from SQLite."""
    conn = database.get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM refunds ORDER BY created_at DESC").fetchall()
        return [database._row_to_refund_dict(r) for r in rows]
    finally:
        conn.close()


def fetch_actual_activity_summary(
    db_path: Path | str = config.APP_DB_PATH,
) -> dict[str, int]:
    """Return actual prototype SQLite table counts (kept strictly separate from modeled analytics)."""
    conn = database.get_connection(db_path)
    try:
        return {
            "total_orders": int(conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]),
            "refund_requests": int(conn.execute("SELECT COUNT(*) FROM refund_requests").fetchone()[0]),
            "pending_approvals": int(
                conn.execute(
                    "SELECT COUNT(*) FROM refund_requests WHERE request_status = 'pending_approval'"
                ).fetchone()[0]
            ),
            "approvals_recorded": int(conn.execute("SELECT COUNT(*) FROM approvals").fetchone()[0]),
            "simulated_refunds": int(conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]),
            "audit_events": int(conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0]),
        }
    finally:
        conn.close()


def is_designated_demo_db_pair(
    db_path: Path | str,
    checkpoint_db_path: Path | str,
    *,
    allowed_pairs: Optional[set[tuple[Path, Path]]] = None,
) -> bool:
    """Return True ONLY when (db_path, checkpoint_db_path) is an explicitly designated demo pair.

    Ordinary application databases (such as data/shopkart.db and data/shopkart_checkpoints.db)
    return False and can never be wiped by the UI demo reset operation.
    """
    app_p = Path(db_path).resolve()
    ckpt_p = Path(checkpoint_db_path).resolve()

    default_demo_pair = (
        config.DEMO_APP_DB_PATH.resolve(),
        config.DEMO_CHECKPOINT_DB_PATH.resolve(),
    )
    permitted = allowed_pairs if allowed_pairs is not None else {default_demo_pair}
    resolved_permitted = {(a.resolve(), c.resolve()) for a, c in permitted}
    if (app_p, ckpt_p) not in resolved_permitted:
        return False
    return (
        app_p.suffix == ".db"
        and ckpt_p.suffix == ".db"
        and "demo" in app_p.name.lower()
        and "demo" in ckpt_p.name.lower()
    )


def reset_demo_databases(
    db_path: Path | str,
    checkpoint_db_path: Path | str,
    *,
    allowed_pairs: Optional[set[tuple[Path, Path]]] = None,
) -> dict[str, Any]:
    """Explicitly reset ONLY designated demonstration .db files and re-seed from data/orders.json.

    Safety guard: strictly refuses ordinary application databases (such as data/shopkart.db),
    arbitrary .db files in data/, or non-demo paths. Never invoked automatically at startup.
    """
    app_p = Path(db_path).resolve()
    ckpt_p = Path(checkpoint_db_path).resolve()

    if not is_designated_demo_db_pair(app_p, ckpt_p, allowed_pairs=allowed_pairs):
        raise ValueError(
            "Refusing to reset database pair: only explicitly designated demonstration "
            f"databases ({config.DEMO_APP_DB_PATH.name} and {config.DEMO_CHECKPOINT_DB_PATH.name}) "
            "may be reset."
        )

    for target in (app_p, ckpt_p):
        for suffix in ("", "-wal", "-shm", "-journal"):
            candidate = Path(f"{target}{suffix}")
            if candidate.exists():
                candidate.unlink()

    init_info = database.init_database(app_p, seed_orders=True)
    saver, conn = graph.create_sqlite_checkpointer(ckpt_p)
    conn.close()
    return {
        "reset": True,
        "db_path": str(app_p),
        "checkpoint_db_path": str(ckpt_p),
        "seeded_orders": init_info["total_orders"],
    }
