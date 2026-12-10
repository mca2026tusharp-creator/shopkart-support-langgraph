"""Unit tests for sample datasets (data/*.json) and configuration (config.py)."""

import json
import math

import config


def _load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def test_datasets_load_successfully() -> None:
    orders = _load_json(config.ORDERS_FILE)
    products = _load_json(config.PRODUCTS_FILE)
    policy = _load_json(config.REFUND_POLICY_FILE)

    assert isinstance(orders, list)
    assert 12 <= len(orders) <= 15
    assert isinstance(products, list)
    assert len(products) == 10
    assert isinstance(policy, dict)
    assert "sections" in policy


def test_order_ids_and_product_ids_are_unique() -> None:
    orders = _load_json(config.ORDERS_FILE)
    products = _load_json(config.PRODUCTS_FILE)

    order_ids = [order["order_id"] for order in orders]
    product_ids = [product["product_id"] for product in products]

    assert len(order_ids) == len(set(order_ids))
    assert len(product_ids) == len(set(product_ids))


def test_order_product_references_are_valid_and_consistent() -> None:
    orders = _load_json(config.ORDERS_FILE)
    products = _load_json(config.PRODUCTS_FILE)
    product_lookup = {product["product_id"]: product for product in products}

    for order in orders:
        product_id = order["product_id"]
        assert product_id in product_lookup, f"Unknown product_id: {product_id}"
        assert order["product_name"] == product_lookup[product_id]["product_name"]


def test_monetary_values_are_non_negative() -> None:
    orders = _load_json(config.ORDERS_FILE)
    products = _load_json(config.PRODUCTS_FILE)

    for order in orders:
        assert isinstance(order["order_amount"], (int, float))
        assert order["order_amount"] >= 0

    for product in products:
        assert isinstance(product["price"], (int, float))
        assert product["price"] >= 0


def test_required_order_conditions_and_refund_boundaries_exist() -> None:
    orders = _load_json(config.ORDERS_FILE)

    order_statuses = {order["order_status"] for order in orders}
    payment_statuses = {order["payment_status"] for order in orders}
    refund_statuses = {order["refund_status"] for order in orders}
    order_amounts = {order["order_amount"] for order in orders}

    assert {"delivered", "shipped", "processing", "cancelled"}.issubset(order_statuses)
    assert "unpaid" in payment_statuses
    assert "processed" in refund_statuses
    assert {1999.0, 2000.0, 2001.0, 3499.0}.issubset(order_amounts)


def test_refund_policy_sections_and_mandatory_threshold() -> None:
    policy = _load_json(config.REFUND_POLICY_FILE)
    topics = {section["topic"] for section in policy["sections"]}

    required_topics = {
        "general_eligibility",
        "return_window",
        "cancelled_orders",
        "damaged_products",
        "non_returnable_products",
        "previously_refunded_orders",
        "human_approval_requirements",
    }
    assert required_topics.issubset(topics)
    assert policy["mandatory_thresholds"]["auto_refund_max_inr"] == 2000.0
    assert policy["mandatory_thresholds"]["source"] == "original_case_study"


def test_configuration_business_rules_and_distributions() -> None:
    assert config.DAILY_CHAT_VOLUME == 10_000
    assert math.isclose(config.CONFIDENCE_THRESHOLD, 0.7)
    assert math.isclose(config.REFUND_APPROVAL_THRESHOLD_INR, 2000.0)
    assert math.isclose(config.LOW_CONFIDENCE_TRAFFIC_PERCENT, 8.0)

    assert math.isclose(sum(config.INTENT_DISTRIBUTION_PERCENT.values()), 100.0)
    assert config.INTENT_DISTRIBUTION_PERCENT == {
        "order_status": 45.0,
        "refund": 25.0,
        "product_question": 15.0,
        "complaint": 10.0,
        "other": 5.0,
    }

    assert math.isclose(sum(config.REFUND_AMOUNT_DISTRIBUTION_PERCENT.values()), 100.0)
    assert config.REFUND_AMOUNT_DISTRIBUTION_PERCENT == {
        "auto_eligible": 70.0,
        "human_approval_required": 30.0,
    }


def test_configuration_token_pricing_and_assumptions() -> None:
    assert math.isclose(config.INPUT_TOKEN_PRICE_PER_MILLION_INR, 40.0)
    assert math.isclose(config.OUTPUT_TOKEN_PRICE_PER_MILLION_INR, 120.0)

    expected_tokens = {
        "order_status": {"input_tokens": 1800, "output_tokens": 180},
        "refund": {"input_tokens": 4000, "output_tokens": 400},
        "product_question": {"input_tokens": 3100, "output_tokens": 280},
        "human_handoff": {"input_tokens": 1500, "output_tokens": 230},
        "other": {"input_tokens": 900, "output_tokens": 120},
    }
    assert config.TOKEN_ASSUMPTIONS_PER_PATH == expected_tokens
