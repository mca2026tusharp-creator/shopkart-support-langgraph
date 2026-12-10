"""Unit tests for Task 33.1 typed state definition (state.py)."""

from typing import get_type_hints

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.message import add_messages

from state import (
    APPROVAL_STATUSES,
    SUPPORTED_INTENTS,
    SupportState,
    append_trace,
    create_initial_state,
)

REQUIRED_STATE_FIELDS = {
    "messages",
    "intent",
    "confidence",
    "order_id",
    "refund_amount",
    "approval_status",
    "retries",
    "escalate",
}


def test_support_state_contains_all_eight_required_fields() -> None:
    assert REQUIRED_STATE_FIELDS.issubset(set(SupportState.__annotations__.keys()))
    assert SupportState.__required_keys__ == REQUIRED_STATE_FIELDS


def test_execution_trace_reducer_appends_without_mutation() -> None:
    first = [{"node": "classify_intent"}]
    second = [{"node": "order_status"}]
    merged = append_trace(first, second)

    assert merged == [{"node": "classify_intent"}, {"node": "order_status"}]
    assert len(first) == 1
    assert append_trace(None, second) == second


def test_messages_field_uses_langgraph_add_messages_reducer() -> None:
    hints = get_type_hints(SupportState, include_extras=True)
    messages_hint = hints["messages"]
    assert hasattr(messages_hint, "__metadata__")
    assert add_messages in messages_hint.__metadata__

    # Verify reducer appends rather than overwrites existing messages
    existing = [HumanMessage(content="Hi, where is my order?")]
    new_reply = [AIMessage(content="Could you share your order ID?")]
    combined = add_messages(existing, new_reply)
    assert len(combined) == 2
    assert combined[0].content == "Hi, where is my order?"
    assert combined[1].content == "Could you share your order ID?"


def test_supported_intents_and_approval_statuses() -> None:
    assert set(SUPPORTED_INTENTS) == {
        "order_status",
        "refund",
        "product_question",
        "complaint",
        "other",
    }
    assert set(APPROVAL_STATUSES) == {
        "not_required",
        "pending",
        "approved",
        "rejected",
    }


def test_initial_state_defaults_without_message() -> None:
    state = create_initial_state()
    assert set(state.keys()) == REQUIRED_STATE_FIELDS
    assert state["messages"] == []
    assert state["intent"] is None
    assert state["confidence"] == 0.0
    assert state["order_id"] is None
    assert state["refund_amount"] == 0.0
    assert state["approval_status"] == "not_required"
    assert state["retries"] == 0
    assert state["escalate"] is False


def test_initial_state_preserves_customer_message_without_fabricating_fields() -> None:
    query = "Please refund my order ORD-1004 worth INR 3499."
    state = create_initial_state(query)

    assert len(state["messages"]) == 1
    assert isinstance(state["messages"][0], HumanMessage)
    assert state["messages"][0].content == query

    # Initialization must not pre-fill classification, lookup, or approval fields
    assert state["intent"] is None
    assert state["confidence"] == 0.0
    assert state["order_id"] is None
    assert state["refund_amount"] == 0.0
    assert state["approval_status"] == "not_required"
    assert state["retries"] == 0
    assert state["escalate"] is False


def test_separate_state_instances_do_not_share_mutable_history() -> None:
    state_one = create_initial_state("Check order ORD-1001")
    state_two = create_initial_state("Check order ORD-1002")

    state_one["messages"].append(AIMessage(content="Looking up ORD-1001."))
    state_one["retries"] = 1

    assert len(state_one["messages"]) == 2
    assert len(state_two["messages"]) == 1
    assert state_two["messages"][0].content == "Check order ORD-1002"
    assert state_two["retries"] == 0
