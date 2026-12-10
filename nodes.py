"""LangGraph node functions for the ShopKart Customer Support workflow (Phase 5).

Implements all nine nodes (classify_intent, order_status, refund_policy,
process_refund, human_approval, escalate_human, respond, product_rag,
other_help_menu) with:
- Authoritative SQLite order and refund persistence (database.py)
- Genuine LangGraph interrupt() human-in-the-loop approval (approval_service.py)
- Guarded, atomic simulated refund execution (never real financial transfers)
- Deterministic customer-facing financial response templates
"""

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Optional

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.types import interrupt

import approval_service
import classifier
import config
import database
import refund_service
import retrieval
import tools
from state import SupportState

HELP_MENU_TEXT: str = (
    "Welcome to ShopKart Customer Support. Here is what I can help you with:\n"
    "1. Order Status — Share your order ID (for example, ORD-1001) to check delivery or shipping progress.\n"
    "2. Refunds & Returns — Ask about our refund policy or share an order ID to check refund eligibility.\n"
    "3. Product Questions — Ask about product specifications, pricing, warranty, or stock availability.\n"
    "4. Complaints & Human Support — Let us know if you have a complaint or would like a human agent handoff."
)

_EXPLICIT_REFUND_REQUEST_PHRASES: tuple[str, ...] = (
    "want a refund",
    "want my money back",
    "need a refund",
    "refund my order",
    "refund my",
    "return my order",
    "return my",
    "issue a refund",
    "process a refund",
    "give me a refund",
    "cancel and refund",
    "approve my refund",
    "approve refund",
)

_POLICY_INFO_KEYWORDS: tuple[str, ...] = (
    "policy",
    "return window",
    "how many days",
    "what is",
    "when does",
    "approval",
    "threshold",
    "rules",
    "eligible",
    "non-returnable",
    "damaged",
    "cancelled orders",
)

_DAMAGED_KEYWORDS: tuple[str, ...] = (
    "damaged",
    "broken",
    "defective",
    "cracked",
    "not working",
    "faulty",
)

_WRONG_ITEM_KEYWORDS: tuple[str, ...] = (
    "wrong item",
    "wrong product",
    "different item",
)


def _format_inr_display(amount: float | int | str | Decimal) -> str:
    """Format INR cleanly (e.g., 1999.00 -> '1,999', 2000.50 -> '2,000.50')."""
    dec = Decimal(str(amount)).quantize(Decimal("0.01"))
    if dec == dec.to_integral_value():
        return f"{int(dec):,}"
    return f"{dec:,.2f}"


def _get_latest_customer_text(messages: list[AnyMessage]) -> str:
    """Return the latest customer HumanMessage text, or empty string if absent."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage) and isinstance(message.content, str):
            return message.content.strip()
    return ""


def _make_trace_entry(node_name: str, details: dict[str, Any]) -> list[dict[str, Any]]:
    """Create a safe, non-sensitive execution trace record for a running node."""
    return [{"node": node_name, **details}]


def is_informational_refund_policy_query(
    query: str,
    customer_order_ids: list[str],
) -> bool:
    """Distinguish general refund-policy questions from explicit order refund requests."""
    if customer_order_ids:
        return False
    lowered = query.lower().strip()
    if not lowered:
        return False
    if any(phrase in lowered for phrase in _EXPLICIT_REFUND_REQUEST_PHRASES):
        return False
    return any(keyword in lowered for keyword in _POLICY_INFO_KEYWORDS)


def _format_offline_rag_answer(
    query: str,
    retrieved_docs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic offline grounded summary used ONLY when use_offline_mock=True."""
    if not query.strip() or not retrieved_docs:
        return retrieval.generate_grounded_response(query, [], llm=None)

    lines = ["[OFFLINE MOCK SUMMARY — Verified ShopKart Context]"]
    source_ids: list[str] = []
    for doc in retrieved_docs:
        source_ids.append(doc["doc_id"])
        lines.append(f"- [{doc['doc_id']}] {doc['title']}: {doc['content']}")
    return {
        "answer": "\n".join(lines),
        "sources": source_ids,
        "cited_sources": list(source_ids),
        "invalid_citations": [],
        "retrieved_documents": retrieved_docs,
        "context_passed": "\n".join(doc["content"] for doc in retrieved_docs),
        "grounded": True,
        "llm_called": False,
    }


def classify_intent_node(
    state: SupportState,
    *,
    llm: Any = None,
    offline_classifier: Optional[
        Callable[[str, list[AnyMessage]], classifier.ClassificationResult]
    ] = None,
    use_offline_mock: bool = False,
) -> dict[str, Any]:
    """Node 1: Classify customer intent and reset per-request financial/working fields."""
    cls_update = classifier.classify_intent(
        state,
        llm=llm,
        offline_classifier=offline_classifier,
        use_offline_mock=use_offline_mock,
    )

    # Reset per-request financial/approval/workflow fields so stale state from an
    # unrelated earlier request can never carry over into a new workflow.
    return {
        **cls_update,
        "refund_amount": 0.0,
        "approval_status": "not_required",
        "verified_order": None,
        "retrieved_documents": [],
        "source_ids": [],
        "refund_eligibility": None,
        "response_text": "",
        "handoff_summary": None,
        "refund_request_id": None,
        "approval_id": None,
        "refund_transaction_id": None,
        "refund_executed": False,
        "workflow_status": "classified" if cls_update.get("intent") else "classification_failed",
        "execution_trace": _make_trace_entry(
            "classify_intent",
            {
                "intent": cls_update.get("intent"),
                "confidence": cls_update.get("confidence"),
                "order_id": cls_update.get("order_id"),
                "escalate": cls_update.get("escalate"),
            },
        ),
    }


def order_status_node(
    state: SupportState,
    *,
    db_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Node 2: Validate customer-provided order reference and query authoritative order status."""
    messages = list(state.get("messages", []))
    validation = tools.validate_order_reference(state.get("order_id"), messages)

    if not validation["valid"]:
        return {
            "order_id": None,
            "verified_order": None,
            "workflow_status": "clarification_required",
            "response_text": validation["reason"],
            "execution_trace": _make_trace_entry(
                "order_status",
                {
                    "validation_status": validation["status"],
                    "workflow_status": "clarification_required",
                },
            ),
        }

    verified_order_id = validation["order_id"]
    lookup = tools.lookup_order(verified_order_id, db_path=db_path)

    if not lookup["found"] or lookup["order"] is None:
        return {
            "order_id": verified_order_id,
            "verified_order": None,
            "workflow_status": "order_not_found",
            "response_text": (
                f"{lookup['message']} Please double-check your order ID (for example, ORD-1001)."
            ),
            "execution_trace": _make_trace_entry(
                "order_status",
                {
                    "order_id": verified_order_id,
                    "lookup_status": lookup["status"],
                    "workflow_status": "order_not_found",
                },
            ),
        }

    order = lookup["order"]
    delivery_note = (
        f"Delivered on {order['delivery_date']}."
        if order.get("delivery_date")
        else "Not yet delivered."
    )
    response_text = (
        f"Verified status for order {order['order_id']} ({order['product_name']}):\n"
        f"- Order Status: {order['order_status']}\n"
        f"- Payment Status: {order['payment_status']}\n"
        f"- Order Amount: INR {order['order_amount']:.2f}\n"
        f"- Order Date: {order['order_date']} ({delivery_note})\n"
        f"- Refund Status: {order['refund_status']}"
    )
    return {
        "order_id": order["order_id"],
        "verified_order": order,
        "workflow_status": "order_status_provided",
        "response_text": response_text,
        "execution_trace": _make_trace_entry(
            "order_status",
            {
                "order_id": order["order_id"],
                "order_status": order["order_status"],
                "refund_status": order["refund_status"],
                "workflow_status": "order_status_provided",
            },
        ),
    }


def refund_policy_node(
    state: SupportState,
    *,
    llm: Any = None,
    use_offline_mock: bool = False,
    reference_date: Optional[date | str] = None,
    db_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Node 3: Retrieve refund policy docs and run authoritative eligibility checks."""
    messages = list(state.get("messages", []))
    query = _get_latest_customer_text(messages)
    customer_order_ids = tools.extract_order_ids_from_messages(messages)

    policy_docs = retrieval.retrieve_refund_policies(
        query or "refund policy eligibility approval threshold",
        top_k=3,
        include_mandatory_threshold=True,
    )
    retrieved_source_ids = [doc["doc_id"] for doc in policy_docs]

    # Case A: Informational policy question (no transaction or eligibility evaluation)
    if is_informational_refund_policy_query(query, customer_order_ids):
        if use_offline_mock and llm is None:
            rag_result = _format_offline_rag_answer(query, policy_docs)
        else:
            rag_result = retrieval.generate_grounded_response(query, policy_docs, llm=llm)

        return {
            "order_id": None,
            "verified_order": None,
            "refund_amount": 0.0,
            "refund_eligibility": None,
            "retrieved_documents": policy_docs,
            "source_ids": rag_result["sources"],
            "workflow_status": "policy_info_provided",
            "response_text": rag_result["answer"],
            "execution_trace": _make_trace_entry(
                "refund_policy",
                {
                    "mode": "informational_policy",
                    "source_ids": rag_result["sources"],
                    "workflow_status": "policy_info_provided",
                },
            ),
        }

    # Case B: Explicit refund request -> validate customer-provided order reference first
    validation = tools.validate_order_reference(state.get("order_id"), messages)
    if not validation["valid"]:
        return {
            "order_id": None,
            "verified_order": None,
            "refund_amount": 0.0,
            "refund_eligibility": None,
            "retrieved_documents": policy_docs,
            "source_ids": retrieved_source_ids,
            "workflow_status": "clarification_required",
            "response_text": validation["reason"],
            "execution_trace": _make_trace_entry(
                "refund_policy",
                {
                    "mode": "refund_request",
                    "validation_status": validation["status"],
                    "workflow_status": "clarification_required",
                },
            ),
        }

    verified_order_id = validation["order_id"]
    lookup = tools.lookup_order(verified_order_id, db_path=db_path)
    verified_order = lookup["order"] if lookup["found"] else None

    lowered_query = query.lower()
    is_damaged = any(word in lowered_query for word in _DAMAGED_KEYWORDS)
    is_wrong_item = any(phrase in lowered_query for phrase in _WRONG_ITEM_KEYWORDS)

    eligibility = refund_service.evaluate_refund_eligibility(
        verified_order_id,
        reference_date=reference_date,
        is_damaged=is_damaged,
        is_wrong_item=is_wrong_item,
        damage_verified=False,
        db_path=db_path,
    )

    combined_sources = list(dict.fromkeys(retrieved_source_ids + eligibility["policy_ids"]))
    decision = eligibility["decision"]
    refund_request_id: Optional[str] = None
    thread_id = state.get("thread_id")

    if decision == "auto_eligible":
        workflow_status = "refund_auto_eligible"
        draft_response = eligibility["reason"]
        # Create idempotent persistent request for automatic refunds <= INR 2,000
        if db_path is not None and thread_id:
            req, _ = database.get_or_create_refund_request(
                thread_id=thread_id,
                order_id=verified_order_id,
                verified_amount_paise=database.rupees_to_paise(eligibility["refund_amount_inr"]),
                eligibility_outcome=decision,
                approval_required=False,
                request_status="processing_ready",
                db_path=db_path,
            )
            refund_request_id = req["request_id"]
    elif decision == "requires_human_approval":
        workflow_status = "refund_requires_approval"
        draft_response = eligibility["reason"]
    elif decision == "manual_review":
        workflow_status = "manual_review_required"
        draft_response = eligibility["reason"]
    else:
        workflow_status = "refund_rejected"
        policies_label = ", ".join(eligibility["policy_ids"])
        if "POL-06" in eligibility["policy_ids"]:
            draft_response = (
                f"Order {verified_order_id} has already been refunded. "
                f"No additional refund has been processed. (Reference policy: {policies_label})."
            )
        else:
            draft_response = (
                f"Refund request for order {verified_order_id} cannot be approved: "
                f"{eligibility['reason']} (Reference policies: {policies_label})."
            )

    return {
        "order_id": verified_order_id,
        "verified_order": verified_order,
        "refund_amount": float(eligibility["refund_amount"]),
        "refund_eligibility": eligibility,
        "refund_request_id": refund_request_id,
        "retrieved_documents": policy_docs,
        "source_ids": combined_sources,
        "workflow_status": workflow_status,
        "response_text": draft_response,
        "execution_trace": _make_trace_entry(
            "refund_policy",
            {
                "mode": "refund_request",
                "order_id": verified_order_id,
                "decision": decision,
                "refund_amount": float(eligibility["refund_amount"]),
                "refund_request_id": refund_request_id,
                "source_ids": combined_sources,
                "workflow_status": workflow_status,
            },
        ),
    }


def product_rag_node(
    state: SupportState,
    *,
    llm: Any = None,
    use_offline_mock: bool = False,
) -> dict[str, Any]:
    """Node 4 (Supporting): Retrieve verified product docs and generate a grounded reply."""
    query = _get_latest_customer_text(list(state.get("messages", [])))
    product_docs = retrieval.retrieve_products(query, top_k=3)

    if use_offline_mock and llm is None:
        rag_result = _format_offline_rag_answer(query, product_docs)
    else:
        rag_result = retrieval.generate_grounded_response(query, product_docs, llm=llm)

    workflow_status = "product_answered" if rag_result["grounded"] else "product_not_found"
    return {
        "retrieved_documents": product_docs,
        "source_ids": rag_result["sources"],
        "workflow_status": workflow_status,
        "response_text": rag_result["answer"],
        "execution_trace": _make_trace_entry(
            "product_rag",
            {
                "source_ids": rag_result["sources"],
                "llm_called": rag_result["llm_called"],
                "grounded": rag_result["grounded"],
                "workflow_status": workflow_status,
            },
        ),
    }


def other_help_menu_node(state: SupportState) -> dict[str, Any]:
    """Node 5 (Supporting): Return a static ShopKart help menu without calling Gemini."""
    return {
        "workflow_status": "help_menu_provided",
        "response_text": HELP_MENU_TEXT,
        "execution_trace": _make_trace_entry(
            "other_help_menu",
            {"workflow_status": "help_menu_provided"},
        ),
    }


def human_approval_node(
    state: SupportState,
    *,
    db_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Node 7: Genuine LangGraph interrupt() human-in-the-loop approval node.

    Because LangGraph restarts an interrupted node from the beginning on resume,
    database request creation before interrupt() is strictly idempotent on thread_id.
    On resume, validates the reviewer decision directly against SQLite — never
    trusting arbitrary customer messages or unbacked resume dicts.
    """
    eligibility = state.get("refund_eligibility") or {}
    order_id = eligibility.get("order_id") or state.get("order_id")
    thread_id = state.get("thread_id")

    if not order_id or not thread_id or db_path is None:
        return {
            "escalate": True,
            "approval_status": "pending",
            "workflow_status": "escalated_to_human",
            "response_text": (
                "Human approval workflow could not be initialized due to missing order, "
                "thread, or database context."
            ),
            "execution_trace": _make_trace_entry(
                "human_approval",
                {"workflow_status": "escalated_to_human", "reason": "missing_context"},
            ),
        }

    # Verify authoritative order record and exact paise amount from SQLite
    order = database.get_order_by_id(order_id, db_path=db_path)
    if order is None:
        return {
            "escalate": True,
            "approval_status": "pending",
            "workflow_status": "escalated_to_human",
            "response_text": f"Order {order_id} could not be verified in SQLite for approval.",
            "execution_trace": _make_trace_entry(
                "human_approval",
                {"order_id": order_id, "workflow_status": "escalated_to_human"},
            ),
        }

    authoritative_paise = order["amount_paise"]
    authoritative_inr = f"{database.paise_to_decimal(authoritative_paise):.2f}"
    display_inr = _format_inr_display(authoritative_inr)

    # Idempotent before interrupt(): repeated execution during resume reuses the exact row
    req, _ = database.get_or_create_refund_request(
        thread_id=thread_id,
        order_id=order["order_id"],
        verified_amount_paise=authoritative_paise,
        eligibility_outcome=str(eligibility.get("decision", "requires_human_approval")),
        approval_required=True,
        request_status="pending_approval",
        db_path=db_path,
    )

    interrupt_payload: dict[str, Any] = {
        "request_id": req["request_id"],
        "thread_id": thread_id,
        "order_id": order["order_id"],
        "refund_amount": database.paise_to_float(authoritative_paise),
        "refund_amount_inr": authoritative_inr,
        "reason": f"Refund exceeds INR {config.REFUND_APPROVAL_THRESHOLD_INR:.0f}",
        "status": "pending",
        "customer_message": (
            f"Your refund request for INR {display_inr} requires human approval "
            "and is currently pending."
        ),
    }

    # Genuine LangGraph suspension point: pauses and persists checkpoint until Command(resume=...)
    resume_payload = interrupt(interrupt_payload)

    # --- Execution resumes here after operator calls Command(resume=...) ---
    if not isinstance(resume_payload, dict):
        database.record_audit_log(
            "invalid_approval_blocked",
            thread_id=thread_id,
            request_id=req["request_id"],
            order_id=order["order_id"],
            actor="human_approval_node",
            details="Blocked resume with non-dict approval payload.",
            db_path=db_path,
        )
        return {
            "escalate": True,
            "approval_status": "pending",
            "refund_request_id": req["request_id"],
            "workflow_status": "escalated_to_human",
            "response_text": "Approval decision payload was invalid. Escalating to human support.",
            "execution_trace": _make_trace_entry(
                "human_approval",
                {
                    "request_id": req["request_id"],
                    "workflow_status": "escalated_to_human",
                    "reason": "invalid_resume_payload",
                },
            ),
        }

    submitted_request_id = resume_payload.get("request_id")
    submitted_approval_id = resume_payload.get("approval_id")
    if submitted_request_id and submitted_request_id != req["request_id"]:
        database.record_audit_log(
            "invalid_approval_blocked",
            thread_id=thread_id,
            request_id=req["request_id"],
            order_id=order["order_id"],
            actor="human_approval_node",
            details=(
                f"Mismatched resume request_id={submitted_request_id} "
                f"(expected {req['request_id']})."
            ),
            db_path=db_path,
        )
        return {
            "escalate": True,
            "approval_status": "pending",
            "refund_request_id": req["request_id"],
            "workflow_status": "escalated_to_human",
            "response_text": "Approval request ID mismatch detected. Escalating for manual review.",
            "execution_trace": _make_trace_entry(
                "human_approval",
                {
                    "request_id": req["request_id"],
                    "workflow_status": "escalated_to_human",
                    "reason": "request_id_mismatch",
                },
            ),
        }

    # Validate strictly against the persistent SQLite approval record (never trust payload alone)
    validation = approval_service.validate_approval(
        req["request_id"],
        expected_order_id=order["order_id"],
        expected_thread_id=thread_id,
        expected_amount_inr=authoritative_inr,
        expected_approval_id=submitted_approval_id,
        require_approved=False,
        db_path=db_path,
    )

    if not validation["valid"]:
        database.record_audit_log(
            "invalid_approval_blocked",
            thread_id=thread_id,
            request_id=req["request_id"],
            order_id=order["order_id"],
            actor="human_approval_node",
            details=f"Persistent approval validation failed: {validation['reason']}",
            db_path=db_path,
        )
        return {
            "escalate": True,
            "approval_status": "pending",
            "refund_request_id": req["request_id"],
            "approval_id": None,
            "workflow_status": "escalated_to_human",
            "response_text": (
                f"Approval verification failed: {validation['reason']} "
                "No refund has been processed."
            ),
            "execution_trace": _make_trace_entry(
                "human_approval",
                {
                    "request_id": req["request_id"],
                    "workflow_status": "escalated_to_human",
                    "reason": validation["reason"],
                },
            ),
        }

    if validation["decision"] == "approved":
        return {
            "approval_status": "approved",
            "approval_id": validation["approval_id"],
            "refund_request_id": req["request_id"],
            "refund_amount": database.paise_to_float(authoritative_paise),
            "workflow_status": "approval_verified",
            "execution_trace": _make_trace_entry(
                "human_approval",
                {
                    "request_id": req["request_id"],
                    "approval_id": validation["approval_id"],
                    "decision": "approved",
                    "workflow_status": "approval_verified",
                },
            ),
        }

    # Validated rejection -> routes directly to respond (no refund processed)
    return {
        "approval_status": "rejected",
        "approval_id": validation["approval_id"],
        "refund_request_id": req["request_id"],
        "refund_amount": database.paise_to_float(authoritative_paise),
        "refund_executed": False,
        "workflow_status": "refund_rejected",
        "response_text": "Your refund request was not approved. No refund has been processed.",
        "execution_trace": _make_trace_entry(
            "human_approval",
            {
                "request_id": req["request_id"],
                "approval_id": validation["approval_id"],
                "decision": "rejected",
                "workflow_status": "refund_rejected",
            },
        ),
    }


def process_refund_node(
    state: SupportState,
    *,
    reference_date: Optional[date | str] = None,
    db_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Node 6: Guarded simulated refund execution backed by atomic SQLite transactions.

    Independently re-verifies order existence, payment status, deterministic eligibility,
    authoritative SQLite amount, and (for > INR 2,000) a valid unconsumed persistent
    human approval before recording a simulated refund transaction.
    """
    eligibility = state.get("refund_eligibility")
    order_id = (
        eligibility.get("order_id")
        if isinstance(eligibility, dict) and eligibility.get("order_id")
        else state.get("order_id")
    )
    request_id = state.get("refund_request_id")
    thread_id = state.get("thread_id")

    if not order_id or db_path is None:
        return {
            "escalate": True,
            "refund_executed": False,
            "workflow_status": "refund_processing_failed",
            "response_text": "Refund processing was blocked due to missing verified order or database context.",
            "execution_trace": _make_trace_entry(
                "process_refund",
                {"guard_passed": False, "workflow_status": "refund_processing_failed"},
            ),
        }

    # 1. Verify refund request exists in SQLite
    req = (
        database.get_refund_request_by_id(request_id, db_path=db_path)
        if request_id
        else (
            database.get_refund_request_by_thread_id(thread_id, db_path=db_path)
            if thread_id
            else None
        )
    )
    if req is None:
        database.record_audit_log(
            "invalid_approval_blocked",
            thread_id=thread_id,
            order_id=order_id,
            actor="process_refund",
            details="Blocked refund execution: no persistent refund request exists.",
            db_path=db_path,
        )
        return {
            "escalate": True,
            "refund_executed": False,
            "workflow_status": "refund_processing_failed",
            "response_text": "Refund processing was blocked because no verified refund request exists.",
            "execution_trace": _make_trace_entry(
                "process_refund",
                {"guard_passed": False, "workflow_status": "refund_processing_failed"},
            ),
        }

    request_id = req["request_id"]

    # Crash-recovery check: if THIS exact request already completed, report cleanly without duplicating
    existing_for_request = database.get_refund_by_request_id(request_id, db_path=db_path)
    if existing_for_request is not None:
        return {
            "refund_request_id": request_id,
            "refund_transaction_id": existing_for_request["transaction_id"],
            "refund_amount": existing_for_request["verified_amount"],
            "refund_executed": True,
            "workflow_status": "refund_already_processed",
            "response_text": (
                f"A simulated refund of INR {_format_inr_display(existing_for_request['verified_amount_inr'])} "
                f"was already recorded for order {existing_for_request['order_id']} "
                f"(Transaction ID: {existing_for_request['transaction_id']}). No duplicate refund was created."
            ),
            "execution_trace": _make_trace_entry(
                "process_refund",
                {
                    "order_id": existing_for_request["order_id"],
                    "transaction_id": existing_for_request["transaction_id"],
                    "workflow_status": "refund_already_processed",
                },
            ),
        }

    # 2. Verify order exists in SQLite
    order = database.get_order_by_id(order_id, db_path=db_path)
    if order is None:
        return {
            "refund_executed": False,
            "workflow_status": "refund_processing_failed",
            "response_text": f"Order {order_id} was not found in SQLite. No refund was processed.",
            "execution_trace": _make_trace_entry(
                "process_refund",
                {"guard_passed": False, "workflow_status": "refund_processing_failed"},
            ),
        }

    # 3. Check duplicate refund at order level before re-evaluating eligibility
    if (
        order["refund_status"] == "processed"
        or order["payment_status"] == "refunded"
        or database.get_refund_by_order_id(order["order_id"], db_path=db_path) is not None
    ):
        database.record_audit_log(
            "duplicate_refund_blocked",
            thread_id=thread_id,
            request_id=request_id,
            order_id=order["order_id"],
            actor="process_refund",
            details=f"Execution-time guard blocked duplicate refund for order {order['order_id']}.",
            db_path=db_path,
        )
        return {
            "refund_request_id": request_id,
            "refund_executed": False,
            "workflow_status": "refund_already_processed",
            "response_text": (
                f"Order {order['order_id']} has already been refunded. "
                "No additional refund has been processed."
            ),
            "execution_trace": _make_trace_entry(
                "process_refund",
                {
                    "order_id": order["order_id"],
                    "guard_passed": False,
                    "workflow_status": "refund_already_processed",
                },
            ),
        }

    # 4. Revalidate deterministic eligibility against SQLite at execution time
    recheck = refund_service.evaluate_refund_eligibility(
        order["order_id"],
        reference_date=reference_date,
        db_path=db_path,
    )
    if not recheck["eligible"]:
        return {
            "refund_request_id": request_id,
            "refund_executed": False,
            "workflow_status": "refund_rejected",
            "response_text": (
                f"Refund for order {order['order_id']} was blocked during execution verification: "
                f"{recheck['reason']}"
            ),
            "execution_trace": _make_trace_entry(
                "process_refund",
                {
                    "order_id": order["order_id"],
                    "guard_passed": False,
                    "workflow_status": "refund_rejected",
                },
            ),
        }

    # 5. Confirm authoritative SQLite amount matches request amount
    authoritative_paise = order["amount_paise"]
    authoritative_inr = f"{database.paise_to_decimal(authoritative_paise):.2f}"
    if req["verified_amount_paise"] != authoritative_paise or req["order_id"] != order["order_id"]:
        database.record_audit_log(
            "invalid_approval_blocked",
            thread_id=thread_id,
            request_id=request_id,
            order_id=order["order_id"],
            actor="process_refund",
            details="Refund execution blocked: request amount or order_id mismatch.",
            db_path=db_path,
        )
        return {
            "escalate": True,
            "refund_request_id": request_id,
            "refund_executed": False,
            "workflow_status": "refund_processing_failed",
            "response_text": "Refund processing was blocked due to an order or amount mismatch.",
            "execution_trace": _make_trace_entry(
                "process_refund",
                {"guard_passed": False, "workflow_status": "refund_processing_failed"},
            ),
        }

    # 6. Check mandatory INR 2,000 threshold and independently verify persistent approval
    needs_approval = refund_service.requires_human_approval(authoritative_inr)
    processing_mode = "human_approved" if needs_approval else "automatic"
    verified_approval_id: Optional[str] = None

    if needs_approval:
        approval_check = approval_service.validate_approval(
            request_id,
            expected_order_id=order["order_id"],
            expected_thread_id=req["thread_id"],
            expected_amount_inr=authoritative_inr,
            expected_approval_id=state.get("approval_id"),
            require_approved=True,
            db_path=db_path,
        )
        if not approval_check["valid"]:
            database.record_audit_log(
                "invalid_approval_blocked",
                thread_id=req["thread_id"],
                request_id=request_id,
                order_id=order["order_id"],
                actor="process_refund",
                details=f"Blocked high-value refund execution: {approval_check['reason']}",
                db_path=db_path,
            )
            return {
                "escalate": True,
                "refund_request_id": request_id,
                "refund_executed": False,
                "workflow_status": "escalated_to_human",
                "response_text": (
                    f"Refund processing for order {order['order_id']} (INR {_format_inr_display(authoritative_inr)}) "
                    f"was blocked: {approval_check['reason']}"
                ),
                "execution_trace": _make_trace_entry(
                    "process_refund",
                    {
                        "order_id": order["order_id"],
                        "guard_passed": False,
                        "workflow_status": "escalated_to_human",
                    },
                ),
            }
        verified_approval_id = approval_check["approval_id"]

    # 7. Atomically record simulated refund and update orders/refund_requests/approvals
    tx_result = database.record_simulated_refund_transaction(
        request_id=request_id,
        order_id=order["order_id"],
        verified_amount_paise=authoritative_paise,
        processing_mode=processing_mode,
        approval_id=verified_approval_id,
        db_path=db_path,
    )

    if not tx_result["success"] or tx_result["transaction"] is None:
        status = (
            "refund_already_processed"
            if tx_result["status"] == "duplicate_refund_blocked"
            else "refund_processing_failed"
        )
        return {
            "refund_request_id": request_id,
            "refund_executed": False,
            "workflow_status": status,
            "response_text": f"Refund could not be processed: {tx_result['reason']}",
            "execution_trace": _make_trace_entry(
                "process_refund",
                {
                    "order_id": order["order_id"],
                    "guard_passed": False,
                    "db_status": tx_result["status"],
                    "workflow_status": status,
                },
            ),
        }

    tx = tx_result["transaction"]
    display_inr = _format_inr_display(tx["verified_amount_inr"])
    if processing_mode == "automatic":
        response_text = (
            f"Your eligible refund of INR {display_inr} has been recorded successfully "
            f"in the ShopKart prototype. This is a simulated transaction. "
            f"(Transaction ID: {tx['transaction_id']})"
        )
    else:
        response_text = (
            f"Your refund request has been approved and a simulated refund of INR {display_inr} "
            f"has been recorded. (Transaction ID: {tx['transaction_id']})"
        )

    return {
        "refund_request_id": request_id,
        "approval_id": verified_approval_id,
        "refund_transaction_id": tx["transaction_id"],
        "refund_amount": tx["verified_amount"],
        "approval_status": "approved" if processing_mode == "human_approved" else "not_required",
        "refund_executed": True,
        "workflow_status": "refund_processed_simulated",
        "response_text": response_text,
        "execution_trace": _make_trace_entry(
            "process_refund",
            {
                "guard_passed": True,
                "order_id": order["order_id"],
                "transaction_id": tx["transaction_id"],
                "processing_mode": processing_mode,
                "refund_amount": tx["verified_amount"],
                "refund_executed": True,
                "workflow_status": "refund_processed_simulated",
            },
        ),
    }


def escalate_human_node(state: SupportState) -> dict[str, Any]:
    """Node 8: Mark conversation for human escalation and build a safe handoff summary."""
    intent = state.get("intent")
    confidence = float(state.get("confidence", 0.0))
    order_id = state.get("order_id")
    eligibility = state.get("refund_eligibility")
    approval_status = state.get("approval_status")

    if intent is None:
        escalation_reason = "Intent classification could not be completed reliably."
    elif intent == "complaint":
        escalation_reason = "Customer complaint or explicit request for human assistance."
    elif confidence < config.CONFIDENCE_THRESHOLD:
        escalation_reason = (
            f"Classifier confidence ({confidence:.2f}) is below the "
            f"{config.CONFIDENCE_THRESHOLD:.1f} safety threshold."
        )
    elif isinstance(eligibility, dict) and eligibility.get("decision") == "manual_review":
        escalation_reason = eligibility.get("reason", "Manual refund review required.")
    elif state.get("workflow_status") == "escalated_to_human" and state.get("response_text"):
        escalation_reason = str(state.get("response_text"))
    elif approval_status not in {"not_required", "pending", "rejected"}:
        escalation_reason = (
            f"Unverified or inconsistent approval state ('{approval_status}') blocked."
        )
    else:
        escalation_reason = "Manual human support review requested by routing policy."

    summary_lines = [
        "Human Handoff Summary (Prototype):",
        f"- Classified Intent: {intent if intent is not None else 'unclassified'}",
        f"- Classifier Confidence: {confidence:.2f}",
        f"- Verified Order Reference: {order_id if order_id else 'None provided'}",
        f"- Escalation Reason: {escalation_reason}",
    ]
    if state.get("verified_order"):
        vo = state["verified_order"]
        summary_lines.append(
            f"- Verified Order Details: {vo['product_name']} | status={vo['order_status']} | "
            f"payment={vo['payment_status']} | amount=INR {vo['order_amount']:.2f}"
        )
    if isinstance(eligibility, dict):
        summary_lines.append(
            f"- Refund Eligibility Decision: {eligibility.get('decision')} "
            f"(policies: {', '.join(eligibility.get('policy_ids', []))})"
        )

    handoff_summary = "\n".join(summary_lines)
    response_text = (
        "Your request has been marked for human support review.\n"
        f"Reason: {escalation_reason}\n"
        "Note: This academic prototype prepares a structured handoff summary rather than "
        "connecting to a live support agent."
    )

    return {
        "escalate": True,
        "handoff_summary": handoff_summary,
        "workflow_status": "escalated_to_human",
        "response_text": response_text,
        "execution_trace": _make_trace_entry(
            "escalate_human",
            {
                "escalate": True,
                "reason": escalation_reason,
                "workflow_status": "escalated_to_human",
            },
        ),
    }


def respond_node(state: SupportState) -> dict[str, Any]:
    """Node 9: Terminal node that appends exactly one final AIMessage to conversation history."""
    draft_text = str(state.get("response_text", "")).strip()
    if not draft_text:
        draft_text = (
            "Thank you for contacting ShopKart Support. Please provide more details so we can assist you."
        )

    workflow_status = state.get("workflow_status") or "completed"
    return {
        "messages": [AIMessage(content=draft_text)],
        "response_text": draft_text,
        "workflow_status": workflow_status,
        "execution_trace": _make_trace_entry(
            "respond",
            {"workflow_status": workflow_status},
        ),
    }


def format_trace_for_console(stream_trace: list[dict[str, Any]]) -> str:
    """Format genuine LangGraph stream trace entries (including interrupts) for console output."""
    lines: list[str] = []
    for entry in stream_trace:
        if entry.get("event") == "interrupt":
            payload = entry.get("payload", {})
            lines.append(
                f"Step {entry['step']}: [INTERRUPT] human_approval paused "
                f"(request_id={payload.get('request_id')}, order_id={payload.get('order_id')}, "
                f"amount=INR {payload.get('refund_amount_inr')})"
            )
            continue
        route_info = (
            f" -> route: {entry['routing_decision']}" if entry.get("routing_decision") else ""
        )
        status_info = (
            f" [{entry['workflow_status']}]" if entry.get("workflow_status") else ""
        )
        lines.append(f"Step {entry['step']}: {entry['node']}{status_info}{route_info}")
    return "\n".join(lines)
