"""Typed state definition for the ShopKart LangGraph customer support system.

Preserves the eight mandatory Case Study 33 fields (Task 33.1) as required keys
and defines minimal optional (NotRequired) workflow fields used by Phase 4 graph
nodes to pass verified data, retrieved sources, and actual execution traces.
"""

from typing import Annotated, Any, Literal, NotRequired, Optional, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

IntentType = Literal[
    "order_status",
    "refund",
    "product_question",
    "complaint",
    "other",
]

ApprovalStatus = Literal[
    "not_required",
    "pending",
    "approved",
    "rejected",
]

SUPPORTED_INTENTS: tuple[IntentType, ...] = (
    "order_status",
    "refund",
    "product_question",
    "complaint",
    "other",
)

APPROVAL_STATUSES: tuple[ApprovalStatus, ...] = (
    "not_required",
    "pending",
    "approved",
    "rejected",
)


def append_trace(
    existing: Optional[list[dict[str, Any]]],
    new_entries: Optional[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """LangGraph reducer that accumulates node execution trace entries without mutation."""
    combined = list(existing) if existing else []
    if new_entries:
        combined.extend(new_entries)
    return combined


class SupportState(TypedDict):
    """Shared state passed across nodes in the ShopKart support graph."""

    # Eight mandatory fields from Case Study 33 (Task 33.1)
    # add_messages lets graph nodes append new messages without losing history.
    messages: Annotated[list[AnyMessage], add_messages]
    intent: Optional[IntentType]
    confidence: float
    order_id: Optional[str]
    refund_amount: float
    approval_status: ApprovalStatus
    retries: int
    escalate: bool

    # Minimal optional workflow fields added in Phases 4–5 (all checkpoint-serializable)
    verified_order: NotRequired[Optional[dict[str, Any]]]
    retrieved_documents: NotRequired[list[dict[str, Any]]]
    source_ids: NotRequired[list[str]]
    refund_eligibility: NotRequired[Optional[dict[str, Any]]]
    response_text: NotRequired[str]
    handoff_summary: NotRequired[Optional[str]]
    workflow_status: NotRequired[str]
    execution_trace: NotRequired[Annotated[list[dict[str, Any]], append_trace]]
    thread_id: NotRequired[Optional[str]]
    refund_request_id: NotRequired[Optional[str]]
    approval_id: NotRequired[Optional[str]]
    refund_transaction_id: NotRequired[Optional[str]]
    refund_executed: NotRequired[bool]


def create_initial_state(customer_message: Optional[str] = None) -> SupportState:
    """Create a fresh, independent SupportState for a new customer query.

    No classification, order lookup, or refund approval values are pre-filled;
    those fields are populated by graph nodes during execution.
    """
    initial_messages: list[AnyMessage] = []
    if customer_message:
        initial_messages.append(HumanMessage(content=customer_message))

    return {
        "messages": initial_messages,
        "intent": None,
        "confidence": 0.0,
        "order_id": None,
        "refund_amount": 0.0,
        "approval_status": "not_required",
        "retries": 0,
        "escalate": False,
    }
