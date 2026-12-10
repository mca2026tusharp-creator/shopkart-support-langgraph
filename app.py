"""ShopKart — Intelligent Support Desk (Streamlit Application — Phase 6).

Connects directly to the existing LangGraph StateGraph (graph.py), operator
approval service (approval_service.py), SQLite persistence (database.py), and
deterministic Task 33.3/33.4 analytics (analytics.py) without duplicating
business rules or financial decisions.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

import analytics
import approval_service
import config
import database
import ui_helpers

st.set_page_config(
    page_title="ShopKart — Intelligent Support Desk",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal, clean enterprise styling strictly aligned with the ShopKart color palette
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1.5rem;
    }
    .sk-header {
        background-color: #0F172A;
        color: #FFFFFF;
        padding: 0.9rem 1.25rem;
        border-radius: 6px;
        margin-bottom: 0.85rem;
    }
    .sk-header h1 {
        color: #FFFFFF;
        font-size: 1.45rem;
        margin: 0 0 0.2rem 0;
        font-weight: 600;
    }
    .sk-header p {
        color: #CBD5E1;
        font-size: 0.88rem;
        margin: 0;
    }
    .sk-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
        color: #FFFFFF;
    }
    .sk-meta-box {
        background-color: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_db_paths() -> tuple[Path, Path]:
    """Resolve active SQLite database paths (supports env override for isolated testing)."""
    app_db = Path(os.getenv("SHOPKART_APP_DB", str(config.APP_DB_PATH)))
    ckpt_db = Path(os.getenv("SHOPKART_CKPT_DB", str(config.CHECKPOINT_DB_PATH)))
    return app_db, ckpt_db


def _init_session_state() -> None:
    """Initialize presentation-only Streamlit session state keys safely."""
    defaults: dict[str, Any] = {
        "chat_history": [],
        "lc_messages": [],
        "request_history": [],
        "last_result": None,
        "pending_quick_query": None,
        "last_reviewer_outcome": None,
        "analytics_daily_chats": config.DAILY_CHAT_VOLUME,
        "analytics_days": 30,
        "synced_resolved_threads": set(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _render_status_badge(workflow_status: str) -> None:
    label, hex_color = ui_helpers.format_status_label(workflow_status)
    st.markdown(
        f'<span class="sk-badge" style="background-color: {hex_color};">{label}</span>',
        unsafe_allow_html=True,
    )


def _record_customer_submission(
    query_text: str,
    *,
    use_offline_mock: bool,
    app_db: Path,
    ckpt_db: Path,
) -> None:
    """Submit a customer query once through the compiled graph and update chat presentation state.

    Passes prior conversation context ONLY when the previous request explicitly
    asked for clarification, preventing order IDs from unrelated earlier requests
    from colliding with a new independent order request.
    """
    last_res = st.session_state.get("last_result")
    prior_ctx = (
        st.session_state["lc_messages"]
        if last_res and last_res.get("workflow_status") == "clarification_required"
        else None
    )

    result = ui_helpers.submit_customer_query(
        query_text,
        use_offline_mock=use_offline_mock,
        db_path=app_db,
        checkpoint_db_path=ckpt_db,
        reference_date=ui_helpers.DEMO_REFERENCE_DATE,
        prior_messages=prior_ctx,
    )
    if not result["ok"]:
        st.error(result["error"])
        return

    st.session_state["chat_history"].append(
        {"role": "user", "content": result["query"], "thread_id": result["thread_id"]}
    )
    st.session_state["chat_history"].append(
        {
            "role": "assistant",
            "content": result["assistant_reply"],
            "thread_id": result["thread_id"],
            "workflow_status": result["workflow_status"],
            "interrupted": result["interrupted"],
        }
    )

    st.session_state["lc_messages"].append(HumanMessage(content=result["query"]))
    if not result["interrupted"]:
        st.session_state["lc_messages"].append(AIMessage(content=result["assistant_reply"]))

    st.session_state["request_history"].append(result)
    st.session_state["last_result"] = result


def _render_sidebar(app_db: Path, ckpt_db: Path) -> tuple[str, bool]:
    """Render sidebar navigation, mode controls, disclosures, and safe demo reset."""
    with st.sidebar:
        st.markdown("### ShopKart Support Desk")
        st.caption("MCA Academic Prototype — Case Study 33")
        st.divider()

        page = st.radio(
            "Navigation",
            options=[
                "Customer Support",
                "Human Approval Desk",
                "Graph Explorer",
                "Traffic & Cost Analytics",
                "Audit Records",
            ],
            key="nav_page",
        )

        st.divider()
        api_ready = ui_helpers.is_google_api_key_configured()
        mode_choice = st.radio(
            "Execution Mode",
            options=["Live Gemini", "Offline demonstration"],
            index=0 if api_ready else 1,
            key="execution_mode",
            help="Offline demonstration mode is explicitly selected and never triggered silently on API errors.",
        )
        use_offline_mock = mode_choice == "Offline demonstration"

        if use_offline_mock:
            st.info("Mode: Offline demonstration (simulated classifier; zero Gemini quota used).")
        else:
            if api_ready:
                st.success(f"Mode: Live Gemini ({config.GEMINI_MODEL_NAME}).")
            else:
                st.warning("GOOGLE_API_KEY not found in .env. Switch to Offline demonstration or configure .env.")

        st.divider()
        st.markdown("**Prototype Disclosures**")
        st.caption(
            f"- Academic prototype (not connected to real ShopKart)\n"
            f"- Simulated refunds only (no real payments)\n"
            f"- Demo reference date: `{ui_helpers.DEMO_REFERENCE_DATE}`\n"
            f"- Active SQLite DB: `{app_db.name}`"
        )

        with st.expander("Demo Database Reset (Explicit)", expanded=False):
            if ui_helpers.is_designated_demo_db_pair(app_db, ckpt_db):
                st.caption(
                    f"Resets ONLY the designated demonstration databases ({app_db.name} and {ckpt_db.name}) "
                    "back to the 14 fictional seed orders. Pending approval workflows will be cleared."
                )
                confirm_reset = st.checkbox(
                    "I confirm resetting the designated demo SQLite databases",
                    key="confirm_demo_reset",
                )
                if st.button("Reset Demo Databases", disabled=not confirm_reset, key="btn_reset_demo"):
                    try:
                        info = ui_helpers.reset_demo_databases(app_db, ckpt_db)
                        st.session_state["chat_history"] = []
                        st.session_state["lc_messages"] = []
                        st.session_state["request_history"] = []
                        st.session_state["last_result"] = None
                        st.session_state["last_reviewer_outcome"] = None
                        st.session_state["synced_resolved_threads"] = set()
                        st.success(f"Demo databases reset ({info['seeded_orders']} seed orders loaded).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Reset blocked: {exc}")
            else:
                st.caption(
                    f"Active database (`{app_db.name}`) is an ordinary application database and cannot be "
                    "reset from the UI. To use resettable demo databases, launch with:\n"
                    "`SHOPKART_APP_DB=data/shopkart_demo.db SHOPKART_CKPT_DB=data/shopkart_demo_checkpoints.db "
                    ".venv/bin/python -m streamlit run app.py`"
                )

    return page, use_offline_mock


def _render_customer_support_page(
    use_offline_mock: bool,
    app_db: Path,
    ckpt_db: Path,
) -> None:
    st.markdown(
        '<div class="sk-header">'
        "<h1>ShopKart — Intelligent Support Desk</h1>"
        "<p>Customer Support Interface | Controlled LangGraph Routing, Lexical RAG & Human-in-the-Loop Safety</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    col_chat, col_panel = st.columns([1.65, 1.0], gap="large")

    with col_panel:
        st.subheader("Quick Demonstration Queries")
        st.caption(
            "Select an example query to run through the actual LangGraph workflow. "
            "Note: SQLite preserves state, so previously refunded orders will be rejected on repeat runs."
        )
        for idx, sample_q in enumerate(ui_helpers.QUICK_DEMO_QUERIES):
            if st.button(sample_q, key=f"quick_q_{idx}", width="stretch"):
                st.session_state["pending_quick_query"] = sample_q

        if st.button("Clear Chat View (Session Only)", key="btn_clear_chat", width="stretch"):
            st.session_state["chat_history"] = []
            st.session_state["lc_messages"] = []
            st.session_state["last_result"] = None
            st.rerun()

    # Handle quick query click safely without rerun replay
    queued_query = st.session_state.pop("pending_quick_query", None)
    if queued_query:
        _record_customer_submission(
            queued_query,
            use_offline_mock=use_offline_mock,
            app_db=app_db,
            ckpt_db=ckpt_db,
        )

    # Interactive customer chat input
    user_input = st.chat_input("Ask about an order (e.g., ORD-1001), product, or refund...")
    if user_input:
        _record_customer_submission(
            user_input,
            use_offline_mock=use_offline_mock,
            app_db=app_db,
            ckpt_db=ckpt_db,
        )

    with col_chat:
        st.subheader("Conversation")
        if not st.session_state["chat_history"]:
            st.info(
                "Enter a customer message below or choose a quick demonstration query on the right."
            )
        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg["role"] == "assistant" and msg.get("workflow_status"):
                    _render_status_badge(msg["workflow_status"])
                    if msg.get("interrupted"):
                        st.caption(
                            "Graph execution is paused at human_approval (respond node has not executed yet). "
                            "Customer messages cannot authorize refunds — switch to Human Approval Desk to review."
                        )

        # Allow checking authoritative DB/checkpoint outcome after a reviewer decides
        pending_threads = [
            item
            for item in st.session_state["request_history"]
            if item.get("interrupted") and item["thread_id"] not in st.session_state["synced_resolved_threads"]
        ]
        if pending_threads:
            if st.button("Check Reviewer Decision & Refresh Outcome", key="btn_refresh_outcome"):
                updated_any = False
                for item in pending_threads:
                    latest = ui_helpers.fetch_latest_thread_outcome(
                        item["thread_id"], db_path=app_db, checkpoint_db_path=ckpt_db
                    )
                    if latest and not latest["interrupted"]:
                        st.session_state["synced_resolved_threads"].add(item["thread_id"])
                        st.session_state["chat_history"].append(
                            {
                                "role": "assistant",
                                "content": f"[Updated after Human Review — {item['thread_id']}]\n{latest['assistant_reply']}",
                                "thread_id": item["thread_id"],
                                "workflow_status": latest["workflow_status"],
                                "interrupted": False,
                            }
                        )
                        item["interrupted"] = False
                        item["workflow_status"] = latest["workflow_status"]
                        item["approval_status"] = latest["approval_status"]
                        item["refund_executed"] = latest["refund_executed"]
                        item["refund_transaction_id"] = latest["refund_transaction_id"]
                        st.session_state["last_result"] = item
                        updated_any = True
                if updated_any:
                    st.rerun()
                else:
                    st.info("Pending request(s) are still awaiting human review in the Human Approval Desk.")

    # Structured inspection panel for latest request
    last = st.session_state.get("last_result")
    if last:
        st.divider()
        st.subheader("Latest Request Diagnostics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Intent", last["intent"] or "unclassified")
        m2.metric(
            "LLM-Reported Confidence",
            f"{last['confidence']:.2f}",
            help="Self-reported model confidence (threshold 0.70); not a calibrated probability.",
        )
        m3.metric("Verified Order ID", last["order_id"] or "None")
        m4.metric("Verified Refund Amount", ui_helpers.format_inr_currency(last["refund_amount"]))

        st.caption(
            f"Thread ID: `{last['thread_id']}` | Mode: **{last['mode']}** | "
            f"Approval Status: `{last['approval_status']}` | "
            f"Executed Nodes: `{' -> '.join(last['executed_nodes'])}`"
        )

        if last["interrupted"] and last.get("interrupt_payload"):
            st.warning(
                "Workflow Suspended at `human_approval` (LangGraph `interrupt()`). "
                "The `respond` node has NOT executed yet."
            )
            st.json(last["interrupt_payload"])

        if last.get("refund_executed") and last.get("refund_transaction_id"):
            st.success(
                f"Simulated Refund Recorded — Transaction ID: `{last['refund_transaction_id']}` "
                f"(Request ID: `{last.get('refund_request_id')}`)."
            )

        if last.get("handoff_summary"):
            st.error("Human Escalation Prepared (Prototype Handoff)")
            st.code(last["handoff_summary"], language="text")

        if last.get("source_ids"):
            with st.expander(f"Retrieved Sources ({', '.join(last['source_ids'])})", expanded=False):
                for doc in last.get("retrieved_documents", []):
                    st.markdown(
                        f"**{doc['doc_id']} — {doc['title']}** (TF-IDF relevance: `{doc.get('score', 0.0)}`)"
                    )
                    st.caption(doc["content"])


def _render_approval_desk_page(
    use_offline_mock: bool,
    app_db: Path,
    ckpt_db: Path,
) -> None:
    st.markdown(
        '<div class="sk-header">'
        "<h1>Human Approval Desk</h1>"
        "<p>Prototype Operator Interface for High-Value Refunds (&gt; INR 2,000) — Separate from Customer Chat</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.info(
        "Prototype Notice: Reviewer identifiers are recorded in SQLite for academic auditability only and "
        "do not constitute production authentication or role-based access control (RBAC)."
    )

    # Recovery section: decisions saved in SQLite whose graph checkpoint is still paused
    needing_resume = ui_helpers.fetch_decided_requests_needing_resume(
        db_path=app_db, checkpoint_db_path=ckpt_db
    )
    if needing_resume:
        st.warning(
            "One or more reviewer decisions were already persisted in SQLite, but their LangGraph "
            "workflows still require resumption. Resuming below will NOT create a duplicate approval."
        )
        for rec in needing_resume:
            r_col1, r_col2 = st.columns([3, 1])
            r_col1.write(
                f"**{rec['request_id']}** | Order `{rec['order_id']}` | INR {rec['verified_amount_inr']} | "
                f"Decision: `{rec['decision']}` (`{rec['approval_id']}`) | Thread: `{rec['thread_id']}`"
            )
            if r_col2.button("Retry Graph Resume", key=f"retry_resume_{rec['request_id']}"):
                outcome = ui_helpers.recover_interrupted_workflow_resume(
                    request_id=rec["request_id"],
                    thread_id=rec["thread_id"],
                    approval_id=rec["approval_id"],
                    use_offline_mock=use_offline_mock,
                    db_path=app_db,
                    checkpoint_db_path=ckpt_db,
                )
                st.session_state["last_reviewer_outcome"] = outcome
                st.rerun()

    # Authoritative pending list from SQLite (never cached stale)
    pending = approval_service.get_pending_approvals(db_path=app_db)

    st.subheader(f"Pending High-Value Refund Requests ({len(pending)})")
    if not pending:
        st.success("No refund requests are currently pending human approval.")
    else:
        pending_df = pd.DataFrame(
            [
                {
                    "Request ID": p["request_id"],
                    "Thread ID": p["thread_id"],
                    "Order ID": p["order_id"],
                    "Product": p.get("product_name", ""),
                    "Verified Amount (INR)": p["verified_amount_inr"],
                    "Reason": "Exceeds INR 2,000 automatic limit (POL-07)",
                    "Created At": p["created_at"],
                    "Status": p["request_status"],
                }
                for p in pending
            ]
        )
        st.dataframe(pending_df, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Record Operator Decision & Resume Workflow")

        options_map = {
            f"{p['request_id']} — {p['order_id']} (INR {p['verified_amount_inr']})": p
            for p in pending
        }
        selected_label = st.selectbox(
            "Select Pending Refund Request",
            options=list(options_map.keys()),
            key="selected_pending_request",
        )
        selected = options_map[selected_label]

        with st.form("reviewer_decision_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            reviewer_id = c1.text_input(
                "Reviewer Identifier (Audit Label)",
                value="ops_reviewer_01",
                key="reviewer_id_input",
                help="Recorded in approvals and audit_logs.",
            )
            decision_choice = c2.radio(
                "Decision",
                options=["approved", "rejected"],
                horizontal=True,
                key="reviewer_decision_radio",
            )
            reviewer_reason = st.text_area(
                "Decision Reason (Required)",
                placeholder="Example: Verified delivered order within 7-day return window.",
                key="reviewer_reason_input",
            )
            explicit_confirm = st.checkbox(
                f"I confirm recording this reviewer decision for {selected['request_id']} "
                f"({selected['order_id']}, INR {selected['verified_amount_inr']}) and resuming thread {selected['thread_id']}.",
                key="reviewer_confirm_checkbox",
            )
            submitted = st.form_submit_button("Submit Decision & Resume Graph", type="primary")

        if submitted:
            if not explicit_confirm:
                st.warning("Please check the explicit confirmation box before submitting.")
            elif not reviewer_id.strip() or not reviewer_reason.strip():
                st.warning("Both Reviewer Identifier and Decision Reason are required.")
            else:
                outcome = ui_helpers.execute_reviewer_decision(
                    request_id=selected["request_id"],
                    decision=decision_choice,
                    reviewer_id=reviewer_id.strip(),
                    reviewer_reason=reviewer_reason.strip(),
                    expected_order_id=selected["order_id"],
                    expected_thread_id=selected["thread_id"],
                    expected_amount_inr=selected["verified_amount_inr"],
                    use_offline_mock=use_offline_mock,
                    db_path=app_db,
                    checkpoint_db_path=ckpt_db,
                )
                st.session_state["last_reviewer_outcome"] = outcome

                # Update matching session request trace for Graph Explorer continuity
                if outcome.get("ok"):
                    for req_item in st.session_state["request_history"]:
                        if req_item["thread_id"] == selected["thread_id"]:
                            req_item["interrupted"] = False
                            req_item["workflow_status"] = outcome["workflow_status"]
                            req_item["approval_status"] = decision_choice
                            req_item["refund_executed"] = outcome["refund_executed"]
                            req_item["refund_transaction_id"] = outcome.get("refund_transaction_id")
                            req_item["executed_nodes"].extend(outcome["executed_nodes"])
                            req_item["stream_trace"].extend(outcome["stream_trace"])
                st.rerun()

    last_rev = st.session_state.get("last_reviewer_outcome")
    if last_rev:
        st.divider()
        st.subheader("Latest Reviewer Resume Outcome")
        if last_rev.get("ok"):
            st.success(
                f"Thread `{last_rev['thread_id']}` resumed successfully. "
                f"Resumed nodes: `{' -> '.join(last_rev['executed_nodes'])}` | "
                f"Status: `{last_rev['workflow_status']}`"
            )
            if last_rev.get("refund_transaction_id"):
                st.info(
                    f"Simulated Refund Transaction ID: `{last_rev['refund_transaction_id']}`"
                )
            st.write(f"**Customer-Facing Result:** {last_rev['final_reply']}")
        else:
            st.error(last_rev.get("error", "Reviewer action could not be completed."))


def _render_graph_explorer_page(app_db: Path, ckpt_db: Path) -> None:
    st.markdown(
        '<div class="sk-header">'
        "<h1>Graph Explorer</h1>"
        "<p>Actual Compiled LangGraph StateGraph Topology, Node Responsibilities & Runtime Execution Traces</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    history = st.session_state.get("request_history", [])
    selected_trace_item = None
    executed_nodes: list[str] = []
    interrupted_node = None

    if history:
        labels = [
            f"#{idx + 1} | {item['thread_id']} | {item['query'][:45]} ({item['workflow_status']})"
            for idx, item in enumerate(history)
        ]
        chosen_idx = st.selectbox(
            "Select an Actual Executed Support Request to Highlight",
            options=list(range(len(history))),
            index=len(history) - 1,
            format_func=lambda i: labels[i],
            key="graph_explorer_request_select",
        )
        selected_trace_item = history[chosen_idx]
        executed_nodes = list(selected_trace_item.get("executed_nodes", []))
        if selected_trace_item.get("interrupted"):
            interrupted_node = "human_approval"
    else:
        st.info(
            "No support requests have been executed in this session yet. Showing the compiled graph structure "
            "without fabricated trace highlights."
        )

    visuals = ui_helpers.get_compiled_graph_visuals(
        db_path=app_db,
        checkpoint_db_path=ckpt_db,
        executed_nodes=executed_nodes,
        interrupted_node=interrupted_node,
    )

    c_graph, c_trace = st.columns([1.35, 1.0], gap="large")

    with c_graph:
        st.subheader("Compiled LangGraph StateGraph (Solid = Normal, Dashed = Conditional)")
        st.graphviz_chart(visuals["dot"], width="stretch")
        with st.expander("Exported LangGraph Mermaid Source (draw_mermaid())", expanded=False):
            st.code(visuals["mermaid"], language="mermaid")

    with c_trace:
        st.subheader("Actual Execution Trace")
        if selected_trace_item:
            trace_rows = []
            for entry in selected_trace_item.get("stream_trace", []):
                if entry.get("event") == "interrupt":
                    payload = entry.get("payload", {})
                    trace_rows.append(
                        {
                            "Step": entry["step"],
                            "Event": "INTERRUPT (Paused)",
                            "Node": entry["node"],
                            "Routing Decision": "Suspended awaiting approval",
                            "Workflow Status": "pending_human_approval",
                            "Details": f"req={payload.get('request_id')}, INR {payload.get('refund_amount_inr')}",
                        }
                    )
                else:
                    trace_rows.append(
                        {
                            "Step": entry["step"],
                            "Event": "Node Executed",
                            "Node": entry["node"],
                            "Routing Decision": entry.get("routing_decision") or "-",
                            "Workflow Status": entry.get("workflow_status") or "-",
                            "Details": ", ".join(entry.get("updated_fields", [])),
                        }
                    )
            st.dataframe(pd.DataFrame(trace_rows), width="stretch", hide_index=True)
        else:
            st.caption("Submit a customer query in Customer Support to inspect its genuine runtime trace.")

    st.divider()
    st.subheader("Node Responsibilities (9 Functional Nodes)")
    st.dataframe(pd.DataFrame(ui_helpers.NODE_RESPONSIBILITIES), width="stretch", hide_index=True)


def _render_analytics_page(app_db: Path) -> None:
    st.markdown(
        '<div class="sk-header">'
        "<h1>Traffic &amp; Cost Analytics (Tasks 33.3 &amp; 33.4)</h1>"
        "<p>Modeled Academic Projections Driven Directly by Case Study 33 Constants in config.py</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.info(
        "Modeled Academic Projections Only — These calculations use Case Study 33 traffic and token pricing "
        "assumptions (INR 40 / 1M input tokens, INR 120 / 1M output tokens), not live Gemini billing or SQLite usage."
    )

    c_in1, c_in2, c_in3 = st.columns([1.2, 1.2, 1.0])
    daily_chats = c_in1.number_input(
        "Daily Support Chats",
        min_value=0,
        max_value=1_000_000,
        value=int(st.session_state["analytics_daily_chats"]),
        step=500,
        key="input_daily_chats",
    )
    days = c_in2.number_input(
        "Monthly Projection Days",
        min_value=1,
        max_value=365,
        value=int(st.session_state["analytics_days"]),
        step=1,
        key="input_days",
    )
    with c_in3:
        st.write("")
        st.write("")
        if st.button("Reset to Case Study Defaults (10,000 / 30d)", key="btn_reset_analytics"):
            st.session_state["analytics_daily_chats"] = config.DAILY_CHAT_VOLUME
            st.session_state["analytics_days"] = 30
            st.rerun()

    st.session_state["analytics_daily_chats"] = int(daily_chats)
    st.session_state["analytics_days"] = int(days)

    traffic = analytics.calculate_traffic_analysis(daily_chats=int(daily_chats))
    cost = analytics.calculate_cost_analysis(daily_chats=int(daily_chats), days=int(days))

    # KPI Row 1
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Daily Chats", f"{int(traffic['daily_chats']):,}")
    k2.metric(
        "Automated Paths",
        f"{float(traffic['automated_paths']):,.1f}".rstrip("0").rstrip("."),
        f"{float(traffic['automation_rate_percent']):.1f}% automation",
    )
    k3.metric(
        "Total Human Involvement",
        f"{float(traffic['total_human_involvement']):,.1f}".rstrip("0").rstrip("."),
        f"{float(traffic['human_involvement_percent']):.1f}% human",
    )
    k4.metric(
        "Direct Human Handoffs",
        f"{float(traffic['direct_human_handoffs']):,.1f}".rstrip("0").rstrip("."),
        f"Low-conf + Complaints",
    )

    # KPI Row 2
    k5, k6, k7, k8 = st.columns(4)
    k5.metric(
        "Refund Approval Requests",
        f"{float(traffic['refund_approval_requests']):,.1f}".rstrip("0").rstrip("."),
        "30% of refund volume (> INR 2,000)",
    )
    k6.metric("Estimated Daily LLM Cost", f"INR {cost['displayed_daily_cost_inr']:,.2f}")
    k7.metric(
        f"Estimated {days}-Day Cost",
        f"INR {cost['displayed_monthly_cost_inr']:,.2f}",
    )
    k8.metric("Average Cost per Chat", f"INR {float(cost['average_cost_per_chat_inr']):.7f}")

    st.divider()

    # Charts
    ch1, ch2 = st.columns(2, gap="large")
    with ch1:
        st.subheader("Daily Traffic Distribution by Path")
        traffic_chart_df = pd.DataFrame(
            [
                {"Path": p["label"], "Daily Volume": float(p["daily_volume"])}
                for p in traffic["paths"]
            ]
        ).set_index("Path")
        st.bar_chart(traffic_chart_df, color="#2563EB")

    with ch2:
        st.subheader("Automation vs. Human Involvement")
        split_df = pd.DataFrame(
            {
                "Category": ["Automated Paths", "Direct Human Handoffs", "Refund Approval Requests"],
                "Daily Chats": [
                    float(traffic["automated_paths"]),
                    float(traffic["direct_human_handoffs"]),
                    float(traffic["refund_approval_requests"]),
                ],
            }
        ).set_index("Category")
        st.bar_chart(split_df, color="#0F172A")

    st.subheader("Estimated Daily LLM Cost by Path (INR)")
    cost_chart_df = pd.DataFrame(
        [
            {"Path": r["label"], "Daily Cost (INR)": float(r["daily_cost_inr"])}
            for r in cost["rows"]
        ]
    ).set_index("Path")
    st.bar_chart(cost_chart_df, color="#16A34A")

    st.divider()
    st.subheader("Detailed Traffic Calculation Table (Task 33.3)")
    traffic_table_df = pd.DataFrame(
        [
            {
                "Path": p["label"],
                "Category": p["category"],
                "Daily Volume": float(p["daily_volume"]),
                "Share of Total (%)": f"{float(p['share_of_total_percent']):.2f}%",
                "Notes": p["notes"],
            }
            for p in traffic["paths"]
        ]
    )
    st.dataframe(traffic_table_df, width="stretch", hide_index=True)

    st.subheader("Detailed Token & Cost Calculation Table (Task 33.4)")
    cost_table_df = pd.DataFrame(
        [
            {
                "Path": r["label"],
                "Daily Volume": float(r["daily_volume"]),
                "Input Tokens / Chat": r["input_tokens_per_chat"],
                "Output Tokens / Chat": r["output_tokens_per_chat"],
                "Daily Input Tokens": int(r["daily_input_tokens"]),
                "Daily Output Tokens": int(r["daily_output_tokens"]),
                "Cost / Chat (INR)": f"{r['cost_per_conversation_inr']:.4f}",
                "Daily Cost (INR)": f"{r['daily_cost_inr']:.3f}",
            }
            for r in cost["rows"]
        ]
    )
    st.dataframe(cost_table_df, width="stretch", hide_index=True)

    st.caption(
        f"**Exact Totals:** Daily Input Tokens = `{int(cost['total_daily_input_tokens']):,}` "
        f"(INR `{cost['total_daily_input_cost_inr']:.3f}`) | "
        f"Daily Output Tokens = `{int(cost['total_daily_output_tokens']):,}` "
        f"(INR `{cost['total_daily_output_cost_inr']:.3f}`) | "
        f"Exact Combined Daily Cost = INR `{cost['total_daily_cost_inr']:.3f}` "
        f"(Displayed: INR `{cost['displayed_daily_cost_inr']:.2f}`). "
        f"{cost['assumptions_note']}"
    )

    st.download_button(
        "Download Modeled Cost Table (CSV)",
        data=cost_table_df.to_csv(index=False),
        file_name="shopkart_modeled_cost_analysis.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Actual Prototype Application Activity (Separate from Modeled Projections)")
    st.caption("Live counts directly from the local SQLite database — never blended into Task 33.3/33.4 modeled numbers.")
    actual = ui_helpers.fetch_actual_activity_summary(db_path=app_db)
    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric("Seeded Orders", actual["total_orders"])
    a2.metric("Refund Requests", actual["refund_requests"])
    a3.metric("Pending Approvals", actual["pending_approvals"])
    a4.metric("Simulated Refunds", actual["simulated_refunds"])
    a5.metric("Audit Log Events", actual["audit_events"])


def _render_audit_records_page(app_db: Path) -> None:
    st.markdown(
        '<div class="sk-header">'
        "<h1>Audit Records (Read-Only SQLite Views)</h1>"
        "<p>Genuine Local SQLite Persistence — Internal Customer IDs and Credentials Withheld</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    tab_orders, tab_reqs, tab_apprs, tab_refunds, tab_logs = st.tabs(
        ["Orders", "Refund Requests", "Approvals", "Simulated Refunds", "Audit Events"]
    )

    with tab_orders:
        orders = ui_helpers.fetch_orders_for_audit(db_path=app_db)
        orders_df = pd.DataFrame(orders)
        status_filter = st.multiselect(
            "Filter by Refund Status",
            options=sorted(orders_df["refund_status"].unique().tolist()) if not orders_df.empty else [],
            key="filter_order_refund_status",
        )
        if status_filter and not orders_df.empty:
            orders_df = orders_df[orders_df["refund_status"].isin(status_filter)]
        st.dataframe(orders_df, width="stretch", hide_index=True)
        st.download_button(
            "Export Orders (CSV)",
            data=orders_df.to_csv(index=False),
            file_name="shopkart_orders_audit.csv",
            mime="text/csv",
        )

    with tab_reqs:
        reqs = ui_helpers.fetch_refund_requests_for_audit(db_path=app_db)
        if not reqs:
            st.info("No refund requests have been created yet.")
        else:
            reqs_df = pd.DataFrame(reqs)[
                [
                    "request_id",
                    "thread_id",
                    "order_id",
                    "verified_amount_inr",
                    "eligibility_outcome",
                    "approval_required",
                    "request_status",
                    "created_at",
                    "updated_at",
                ]
            ]
            st.dataframe(reqs_df, width="stretch", hide_index=True)
            st.download_button(
                "Export Refund Requests (CSV)",
                data=reqs_df.to_csv(index=False),
                file_name="shopkart_refund_requests.csv",
                mime="text/csv",
            )

    with tab_apprs:
        apprs = ui_helpers.fetch_approvals_for_audit(db_path=app_db)
        if not apprs:
            st.info("No human approval or rejection decisions have been recorded yet.")
        else:
            apprs_df = pd.DataFrame(apprs)
            st.dataframe(apprs_df, width="stretch", hide_index=True)

    with tab_refunds:
        refunds = ui_helpers.fetch_simulated_refunds_for_audit(db_path=app_db)
        if not refunds:
            st.info("No simulated prototype refund transactions have been recorded yet.")
        else:
            refunds_df = pd.DataFrame(refunds)[
                [
                    "transaction_id",
                    "request_id",
                    "order_id",
                    "verified_amount_inr",
                    "processing_mode",
                    "transaction_status",
                    "is_simulated",
                    "created_at",
                ]
            ]
            st.dataframe(refunds_df, width="stretch", hide_index=True)
            st.download_button(
                "Export Simulated Refunds (CSV)",
                data=refunds_df.to_csv(index=False),
                file_name="shopkart_simulated_refunds.csv",
                mime="text/csv",
            )

    with tab_logs:
        logs = database.get_audit_logs(db_path=app_db)
        if not logs:
            st.info("No audit log events recorded yet.")
        else:
            logs_df = pd.DataFrame(logs)
            event_filter = st.multiselect(
                "Filter by Event Type",
                options=sorted(logs_df["event_type"].unique().tolist()),
                key="filter_audit_events",
            )
            if event_filter:
                logs_df = logs_df[logs_df["event_type"].isin(event_filter)]
            st.dataframe(logs_df, width="stretch", hide_index=True)
            st.download_button(
                "Export Audit Events (CSV)",
                data=logs_df.to_csv(index=False),
                file_name="shopkart_audit_logs.csv",
                mime="text/csv",
            )


def main() -> None:
    app_db, ckpt_db = _get_db_paths()
    # Idempotently ensure SQLite schema & seed orders exist (never overwrites completed refunds)
    database.init_database(app_db, seed_orders=True)
    _init_session_state()

    page, use_offline_mock = _render_sidebar(app_db, ckpt_db)

    if page == "Customer Support":
        _render_customer_support_page(use_offline_mock, app_db, ckpt_db)
    elif page == "Human Approval Desk":
        _render_approval_desk_page(use_offline_mock, app_db, ckpt_db)
    elif page == "Graph Explorer":
        _render_graph_explorer_page(app_db, ckpt_db)
    elif page == "Traffic & Cost Analytics":
        _render_analytics_page(app_db)
    elif page == "Audit Records":
        _render_audit_records_page(app_db)


if __name__ == "__main__":
    main()
