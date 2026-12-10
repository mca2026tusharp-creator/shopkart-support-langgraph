"""Deterministic unit tests for Tasks 33.3 and 33.4 (analytics.py)."""

from decimal import Decimal

import pytest

import analytics
import config


def test_default_traffic_distribution_and_reconciliation() -> None:
    res = analytics.calculate_traffic_analysis()

    assert res["modeled_academic_projection"] is True
    assert res["daily_chats"] == Decimal("10000")
    assert res["low_confidence_handoffs"] == Decimal("800")
    # Low-confidence 8% applied BEFORE intent distribution -> 9,200 high-confidence base
    assert res["high_confidence_requests"] == Decimal("9200")
    assert res["total_refund_requests"] == Decimal("2300")
    assert res["automatic_refund_category"] == Decimal("1610")
    assert res["refund_approval_requests"] == Decimal("690")
    assert res["direct_human_handoffs"] == Decimal("1720")
    assert res["total_human_involvement"] == Decimal("2410")
    assert res["human_involvement_percent"] == Decimal("24.1")
    assert res["automated_paths"] == Decimal("7590")
    assert res["automation_rate_percent"] == Decimal("75.9")
    assert res["reconciled_total"] == Decimal("10000")

    by_key = {p["key"]: p["daily_volume"] for p in res["paths"]}
    assert by_key == {
        "low_confidence_handoff": Decimal("800"),
        "order_status": Decimal("4140"),
        "automatic_refund": Decimal("1610"),
        "refund_approval": Decimal("690"),
        "product_question": Decimal("1380"),
        "complaint_handoff": Decimal("920"),
        "other": Decimal("460"),
    }
    assert sum(by_key.values()) == Decimal("10000")


def test_exact_cost_per_conversation_and_daily_monthly_totals() -> None:
    cost = analytics.calculate_cost_analysis(daily_chats=10_000, days=30)

    assert cost["modeled_academic_projection"] is True
    assert isinstance(cost["total_daily_cost_inr"], Decimal)

    rows = {r["key"]: r for r in cost["rows"]}
    expected_per_chat = {
        "order_status": Decimal("0.0936"),
        "automatic_refund": Decimal("0.2080"),
        "refund_approval": Decimal("0.2080"),
        "product_question": Decimal("0.1576"),
        "complaint_handoff": Decimal("0.0876"),
        "low_confidence_handoff": Decimal("0.0876"),
        "other": Decimal("0.0504"),
    }
    expected_daily_cost = {
        "order_status": Decimal("387.504"),
        "automatic_refund": Decimal("334.880"),
        "refund_approval": Decimal("143.520"),
        "product_question": Decimal("217.488"),
        "complaint_handoff": Decimal("80.592"),
        "low_confidence_handoff": Decimal("70.080"),
        "other": Decimal("23.184"),
    }
    for key in expected_per_chat:
        assert rows[key]["cost_per_conversation_inr"] == expected_per_chat[key]
        assert rows[key]["daily_cost_inr"] == expected_daily_cost[key]

    # Independently verified exact token totals from per-path sums:
    # Output tokens = 745,200 + 644,000 + 276,000 + 386,400 + 211,600 + 184,000 + 55,200 = 2,502,400
    assert cost["total_daily_input_tokens"] == Decimal("23924000")
    assert cost["total_daily_output_tokens"] == Decimal("2502400")
    assert cost["total_daily_input_cost_inr"] == Decimal("956.96")
    assert cost["total_daily_output_cost_inr"] == Decimal("300.288")
    assert cost["total_daily_input_cost_inr"] + cost["total_daily_output_cost_inr"] == cost["total_daily_cost_inr"]
    assert cost["total_daily_cost_inr"] == Decimal("1257.248")
    assert cost["displayed_daily_cost_inr"] == Decimal("1257.25")
    assert cost["monthly_cost_inr"] == Decimal("37717.44")
    assert cost["displayed_monthly_cost_inr"] == Decimal("37717.44")
    assert cost["average_cost_per_chat_inr"] == Decimal("0.1257248")


def test_alternative_daily_volumes_and_zero_traffic() -> None:
    zero_t = analytics.calculate_traffic_analysis(daily_chats=0)
    zero_c = analytics.calculate_cost_analysis(daily_chats=0, days=30)
    assert zero_t["reconciled_total"] == Decimal("0")
    assert zero_t["automation_rate_percent"] == Decimal("0")
    assert zero_c["total_daily_cost_inr"] == Decimal("0")
    assert zero_c["average_cost_per_chat_inr"] == Decimal("0")

    half = analytics.calculate_cost_analysis(daily_chats=5_000, days=30)
    assert half["total_daily_cost_inr"] == Decimal("628.624")
    assert half["monthly_cost_inr"] == Decimal("18858.72")

    odd = analytics.calculate_traffic_analysis(daily_chats=123)
    assert odd["reconciled_total"] == Decimal("123")
    assert odd["automated_paths"] + odd["total_human_involvement"] == Decimal("123")


def test_invalid_configuration_values_rejected() -> None:
    with pytest.raises(ValueError):
        analytics.calculate_traffic_analysis(daily_chats=-1)

    with pytest.raises(ValueError):
        analytics.calculate_cost_analysis(daily_chats=100, days=0)

    with pytest.raises(ValueError):
        analytics.calculate_traffic_analysis(low_confidence_percent=105.0)

    bad_intents = dict(config.INTENT_DISTRIBUTION_PERCENT)
    bad_intents["other"] = 10.0  # totals 105%
    with pytest.raises(ValueError):
        analytics.calculate_traffic_analysis(intent_distribution=bad_intents)

    bad_refunds = {"auto_eligible": 60.0, "human_approval_required": 30.0}  # totals 90%
    with pytest.raises(ValueError):
        analytics.calculate_traffic_analysis(refund_distribution=bad_refunds)

    with pytest.raises(ValueError):
        analytics.calculate_cost_analysis(input_price_per_million=-5.0)
