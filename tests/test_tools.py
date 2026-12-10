"""Deterministic unit tests for order lookup and order-reference validation (tools.py)."""

from langchain_core.messages import AIMessage, HumanMessage

import config
import tools


def test_lookup_order_valid_and_case_normalization() -> None:
    res_upper = tools.lookup_order("ORD-1001")
    res_lower = tools.lookup_order("  ord-1001  ")

    assert res_upper["found"] is True
    assert res_upper["status"] == "found"
    assert res_upper["order_id"] == "ORD-1001"
    assert res_upper["order"]["product_id"] == "PROD-101"
    assert res_upper["order"]["order_amount"] == 1999.0
    # Internal customer_id must not be exposed in customer-facing lookup output
    assert "customer_id" not in res_upper["order"]

    assert res_lower == res_upper


def test_lookup_order_unknown_missing_and_malformed() -> None:
    unknown = tools.lookup_order("ORD-9999")
    assert unknown["found"] is False
    assert unknown["status"] == "not_found"
    assert unknown["order"] is None

    for missing_val in (None, "", "   "):
        missing = tools.lookup_order(missing_val)
        assert missing["found"] is False
        assert missing["status"] == "missing_order_id"
        assert missing["order"] is None

    for bad_val in ("1001", "ORD-ABC", "ORD-1001; DROP TABLE", "ORDER-1001"):
        malformed = tools.lookup_order(bad_val)
        assert malformed["found"] is False
        assert malformed["status"] == "malformed_order_id"
        assert malformed["order"] is None


def test_validate_order_reference_accepts_grounded_and_rejects_invented_ids() -> None:
    # Single grounded ID in customer conversation -> verified
    messages = [HumanMessage(content="Can you check my order ord-1004 please?")]
    verified = tools.validate_order_reference("ORD-1004", messages)
    assert verified["valid"] is True
    assert verified["status"] == "verified"
    assert verified["order_id"] == "ORD-1004"

    # LLM invented an order ID when customer gave none -> rejected
    no_id_messages = [HumanMessage(content="Where is my package?")]
    invented = tools.validate_order_reference("ORD-1001", no_id_messages)
    assert invented["valid"] is False
    assert invented["status"] == "ungrounded_order_id"
    assert invented["order_id"] is None
    assert invented["needs_clarification"] is True

    # LLM returned a different order ID than what customer provided -> rejected
    mismatch = tools.validate_order_reference("ORD-1002", messages)
    assert mismatch["valid"] is False
    assert mismatch["status"] == "ungrounded_order_id"
    assert mismatch["order_id"] is None

    # Assistant message mentioning an order ID must NOT count as customer-provided
    assistant_only = [
        AIMessage(content="For example, ORD-1001 is a valid order format."),
        HumanMessage(content="Please refund my order."),
    ]
    from_assistant = tools.validate_order_reference("ORD-1001", assistant_only)
    assert from_assistant["valid"] is False
    assert from_assistant["status"] == "ungrounded_order_id"


def test_validate_order_reference_handles_multiple_conflicting_ids() -> None:
    messages = [
        HumanMessage(content="First check ORD-1001."),
        AIMessage(content="Sure, checking."),
        HumanMessage(content="Actually, refund ORD-1004 instead."),
    ]
    result = tools.validate_order_reference("ORD-1004", messages)

    assert result["valid"] is False
    assert result["status"] == "ambiguous_multiple_orders"
    assert result["order_id"] is None
    assert result["mentioned_order_ids"] == ["ORD-1001", "ORD-1004"]
    assert result["needs_clarification"] is True


def test_lookup_order_does_not_modify_orders_json_dataset() -> None:
    before_bytes = config.ORDERS_FILE.read_bytes()

    result = tools.lookup_order("ORD-1001")
    assert result["found"] is True
    # Mutating returned dictionary must not affect source file or subsequent lookups
    result["order"]["order_amount"] = 1.0

    fresh_lookup = tools.lookup_order("ORD-1001")
    assert fresh_lookup["order"]["order_amount"] == 1999.0
    assert config.ORDERS_FILE.read_bytes() == before_bytes


def test_langchain_tool_wrapper_explicit_invocation() -> None:
    result = tools.lookup_order_tool.invoke({"order_id": "ORD-1002"})
    assert result["found"] is True
    assert result["order_id"] == "ORD-1002"
    assert result["order"]["order_amount"] == 2000.0
