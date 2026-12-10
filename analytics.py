"""Deterministic Traffic (Task 33.3) and LLM Cost (Task 33.4) Analytics for ShopKart.

All calculations use Python Decimal arithmetic driven directly by Case Study 33
constants in config.py without hardcoding output totals or premature rounding.

Important note:
These metrics are modeled academic projections based on Case Study 33 assumptions,
not live Gemini API billing or actual SQLite prototype usage counts.
"""

from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Optional

import config

ONE_MILLION = Decimal("1000000")
ONE_HUNDRED = Decimal("100")
TWO_PLACES = Decimal("0.01")


def _to_dec(value: float | int | str | Decimal) -> Decimal:
    return Decimal(str(value))


def validate_analytics_inputs(
    *,
    daily_chats: int,
    days: int = 30,
    low_confidence_percent: float = config.LOW_CONFIDENCE_TRAFFIC_PERCENT,
    intent_distribution: Optional[dict[str, float]] = None,
    refund_distribution: Optional[dict[str, float]] = None,
    input_price_per_million: float = config.INPUT_TOKEN_PRICE_PER_MILLION_INR,
    output_price_per_million: float = config.OUTPUT_TOKEN_PRICE_PER_MILLION_INR,
    token_assumptions: Optional[dict[str, dict[str, int]]] = None,
) -> None:
    """Validate business rule percentages, traffic volume, days, and token pricing."""
    if not isinstance(daily_chats, int) or isinstance(daily_chats, bool) or daily_chats < 0:
        raise ValueError("daily_chats must be a non-negative integer.")
    if not isinstance(days, int) or isinstance(days, bool) or days <= 0:
        raise ValueError("days must be a positive integer.")

    low_conf = _to_dec(low_confidence_percent)
    if low_conf < Decimal("0") or low_conf > ONE_HUNDRED:
        raise ValueError("low_confidence_percent must be between 0 and 100.")

    intents = intent_distribution or config.INTENT_DISTRIBUTION_PERCENT
    required_intents = {"order_status", "refund", "product_question", "complaint", "other"}
    if not required_intents.issubset(set(intents.keys())):
        raise ValueError(f"intent_distribution must contain keys: {sorted(required_intents)}")
    if any(_to_dec(v) < Decimal("0") for v in intents.values()):
        raise ValueError("intent_distribution percentages cannot be negative.")
    if sum(_to_dec(v) for v in intents.values()) != ONE_HUNDRED:
        raise ValueError("intent_distribution percentages must total exactly 100%.")

    refunds = refund_distribution or config.REFUND_AMOUNT_DISTRIBUTION_PERCENT
    required_refunds = {"auto_eligible", "human_approval_required"}
    if not required_refunds.issubset(set(refunds.keys())):
        raise ValueError(f"refund_distribution must contain keys: {sorted(required_refunds)}")
    if any(_to_dec(v) < Decimal("0") for v in refunds.values()):
        raise ValueError("refund_distribution percentages cannot be negative.")
    if sum(_to_dec(v) for v in refunds.values()) != ONE_HUNDRED:
        raise ValueError("refund_distribution percentages must total exactly 100%.")

    if _to_dec(input_price_per_million) < Decimal("0") or _to_dec(output_price_per_million) < Decimal("0"):
        raise ValueError("Token prices cannot be negative.")

    tokens = token_assumptions or config.TOKEN_ASSUMPTIONS_PER_PATH
    required_token_paths = {"order_status", "refund", "product_question", "human_handoff", "other"}
    if not required_token_paths.issubset(set(tokens.keys())):
        raise ValueError(f"token_assumptions must contain keys: {sorted(required_token_paths)}")
    for path_key, counts in tokens.items():
        if counts.get("input_tokens", -1) < 0 or counts.get("output_tokens", -1) < 0:
            raise ValueError(f"Token counts for '{path_key}' cannot be negative.")


def calculate_traffic_analysis(
    daily_chats: int = config.DAILY_CHAT_VOLUME,
    *,
    low_confidence_percent: float = config.LOW_CONFIDENCE_TRAFFIC_PERCENT,
    intent_distribution: Optional[dict[str, float]] = None,
    refund_distribution: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    """Compute Task 33.3 daily traffic distribution using exact Decimal math.

    Low-confidence routing (< 0.7) is applied first before applying the intent
    distribution to the remaining high-confidence chats. Returns exact expected
    Decimal volumes so all 7 paths reconcile identically to daily_chats.
    """
    intents = intent_distribution or config.INTENT_DISTRIBUTION_PERCENT
    refunds = refund_distribution or config.REFUND_AMOUNT_DISTRIBUTION_PERCENT
    validate_analytics_inputs(
        daily_chats=daily_chats,
        low_confidence_percent=low_confidence_percent,
        intent_distribution=intents,
        refund_distribution=refunds,
    )

    total = Decimal(daily_chats)
    low_conf_share = _to_dec(low_confidence_percent) / ONE_HUNDRED
    low_conf_volume = total * low_conf_share
    high_conf_volume = total - low_conf_volume

    order_status_vol = high_conf_volume * (_to_dec(intents["order_status"]) / ONE_HUNDRED)
    refund_total_vol = high_conf_volume * (_to_dec(intents["refund"]) / ONE_HUNDRED)
    auto_refund_vol = refund_total_vol * (_to_dec(refunds["auto_eligible"]) / ONE_HUNDRED)
    human_refund_vol = refund_total_vol * (_to_dec(refunds["human_approval_required"]) / ONE_HUNDRED)
    product_vol = high_conf_volume * (_to_dec(intents["product_question"]) / ONE_HUNDRED)
    complaint_vol = high_conf_volume * (_to_dec(intents["complaint"]) / ONE_HUNDRED)
    other_vol = high_conf_volume * (_to_dec(intents["other"]) / ONE_HUNDRED)

    direct_human_handoffs = low_conf_volume + complaint_vol
    refund_approval_requests = human_refund_vol
    total_human_involvement = direct_human_handoffs + refund_approval_requests
    automated_paths = order_status_vol + auto_refund_vol + product_vol + other_vol

    reconciled_total = (
        low_conf_volume
        + order_status_vol
        + auto_refund_vol
        + human_refund_vol
        + product_vol
        + complaint_vol
        + other_vol
    )
    if reconciled_total != total:
        raise ValueError(
            f"Traffic path volumes ({reconciled_total}) do not reconcile to daily_chats ({total})."
        )

    if total > Decimal("0"):
        human_involvement_pct = (total_human_involvement / total) * ONE_HUNDRED
        automation_pct = (automated_paths / total) * ONE_HUNDRED
    else:
        human_involvement_pct = Decimal("0")
        automation_pct = Decimal("0")

    paths = [
        {
            "key": "low_confidence_handoff",
            "label": "Low-confidence handoff",
            "category": "Human Handoff",
            "token_profile": "human_handoff",
            "daily_volume": low_conf_volume,
            "share_of_total_percent": (low_conf_volume / total * ONE_HUNDRED) if total > 0 else Decimal("0"),
            "notes": f"Confidence < {config.CONFIDENCE_THRESHOLD} routed directly to human",
        },
        {
            "key": "order_status",
            "label": "Order status",
            "category": "Automated",
            "token_profile": "order_status",
            "daily_volume": order_status_vol,
            "share_of_total_percent": (order_status_vol / total * ONE_HUNDRED) if total > 0 else Decimal("0"),
            "notes": "45% of high-confidence chats",
        },
        {
            "key": "automatic_refund",
            "label": "Automatic refund",
            "category": "Automated",
            "token_profile": "refund",
            "daily_volume": auto_refund_vol,
            "share_of_total_percent": (auto_refund_vol / total * ONE_HUNDRED) if total > 0 else Decimal("0"),
            "notes": "Modeled <= INR 2,000 category (70% of refunds); not guaranteed eligible",
        },
        {
            "key": "refund_approval",
            "label": "Refund approval",
            "category": "Human Approval",
            "token_profile": "refund",
            "daily_volume": human_refund_vol,
            "share_of_total_percent": (human_refund_vol / total * ONE_HUNDRED) if total > 0 else Decimal("0"),
            "notes": "Modeled > INR 2,000 category (30% of refunds) requiring human review",
        },
        {
            "key": "product_question",
            "label": "Product question",
            "category": "Automated",
            "token_profile": "product_question",
            "daily_volume": product_vol,
            "share_of_total_percent": (product_vol / total * ONE_HUNDRED) if total > 0 else Decimal("0"),
            "notes": "15% of high-confidence chats (Product RAG)",
        },
        {
            "key": "complaint_handoff",
            "label": "Complaint handoff",
            "category": "Human Handoff",
            "token_profile": "human_handoff",
            "daily_volume": complaint_vol,
            "share_of_total_percent": (complaint_vol / total * ONE_HUNDRED) if total > 0 else Decimal("0"),
            "notes": "10% of high-confidence chats; always escalated to human",
        },
        {
            "key": "other",
            "label": "Other",
            "category": "Automated",
            "token_profile": "other",
            "daily_volume": other_vol,
            "share_of_total_percent": (other_vol / total * ONE_HUNDRED) if total > 0 else Decimal("0"),
            "notes": "5% of high-confidence chats (help menu)",
        },
    ]

    return {
        "modeled_academic_projection": True,
        "daily_chats": total,
        "high_confidence_requests": high_conf_volume,
        "low_confidence_handoffs": low_conf_volume,
        "total_refund_requests": refund_total_vol,
        "automatic_refund_category": auto_refund_vol,
        "refund_approval_requests": refund_approval_requests,
        "direct_human_handoffs": direct_human_handoffs,
        "total_human_involvement": total_human_involvement,
        "human_involvement_percent": human_involvement_pct,
        "automated_paths": automated_paths,
        "automation_rate_percent": automation_pct,
        "reconciled_total": reconciled_total,
        "paths": paths,
    }


def calculate_cost_per_conversation(
    input_tokens: int,
    output_tokens: int,
    *,
    input_price_per_million: float = config.INPUT_TOKEN_PRICE_PER_MILLION_INR,
    output_price_per_million: float = config.OUTPUT_TOKEN_PRICE_PER_MILLION_INR,
) -> Decimal:
    """Calculate exact INR LLM cost for one conversation using Decimal math."""
    in_cost = (Decimal(input_tokens) / ONE_MILLION) * _to_dec(input_price_per_million)
    out_cost = (Decimal(output_tokens) / ONE_MILLION) * _to_dec(output_price_per_million)
    return in_cost + out_cost


def calculate_cost_analysis(
    daily_chats: int = config.DAILY_CHAT_VOLUME,
    days: int = 30,
    *,
    input_price_per_million: float = config.INPUT_TOKEN_PRICE_PER_MILLION_INR,
    output_price_per_million: float = config.OUTPUT_TOKEN_PRICE_PER_MILLION_INR,
    token_assumptions: Optional[dict[str, dict[str, int]]] = None,
) -> dict[str, Any]:
    """Compute Task 33.4 per-path and aggregate LLM token & INR cost projections.

    Uses exact Decimal arithmetic with no premature rounding. Note that Case Study 33
    does not specify a separate LLM token budget for the human approval step; both
    automatic and human-approval refund paths use the prescribed refund token profile
    (4,000 input / 400 output tokens).
    """
    tokens = token_assumptions or config.TOKEN_ASSUMPTIONS_PER_PATH
    validate_analytics_inputs(
        daily_chats=daily_chats,
        days=days,
        input_price_per_million=input_price_per_million,
        output_price_per_million=output_price_per_million,
        token_assumptions=tokens,
    )

    traffic = calculate_traffic_analysis(daily_chats=daily_chats)
    in_price = _to_dec(input_price_per_million)
    out_price = _to_dec(output_price_per_million)

    # Ordering matching the Case Study 33 cost table
    ordered_keys = [
        "order_status",
        "automatic_refund",
        "refund_approval",
        "product_question",
        "complaint_handoff",
        "low_confidence_handoff",
        "other",
    ]
    path_lookup = {item["key"]: item for item in traffic["paths"]}

    cost_rows: list[dict[str, Any]] = []
    total_daily_input_tokens = Decimal("0")
    total_daily_output_tokens = Decimal("0")
    total_daily_input_cost = Decimal("0")
    total_daily_output_cost = Decimal("0")
    total_daily_cost = Decimal("0")

    for key in ordered_keys:
        path = path_lookup[key]
        profile = tokens[path["token_profile"]]
        in_tok = int(profile["input_tokens"])
        out_tok = int(profile["output_tokens"])
        vol: Decimal = path["daily_volume"]

        cost_per_chat = calculate_cost_per_conversation(
            in_tok,
            out_tok,
            input_price_per_million=input_price_per_million,
            output_price_per_million=output_price_per_million,
        )
        daily_in_tokens = vol * Decimal(in_tok)
        daily_out_tokens = vol * Decimal(out_tok)
        daily_in_cost = (daily_in_tokens / ONE_MILLION) * in_price
        daily_out_cost = (daily_out_tokens / ONE_MILLION) * out_price
        daily_cost = vol * cost_per_chat

        total_daily_input_tokens += daily_in_tokens
        total_daily_output_tokens += daily_out_tokens
        total_daily_input_cost += daily_in_cost
        total_daily_output_cost += daily_out_cost
        total_daily_cost += daily_cost

        cost_rows.append(
            {
                "key": key,
                "label": path["label"],
                "category": path["category"],
                "token_profile": path["token_profile"],
                "daily_volume": vol,
                "input_tokens_per_chat": in_tok,
                "output_tokens_per_chat": out_tok,
                "daily_input_tokens": daily_in_tokens,
                "daily_output_tokens": daily_out_tokens,
                "cost_per_conversation_inr": cost_per_chat,
                "daily_input_cost_inr": daily_in_cost,
                "daily_output_cost_inr": daily_out_cost,
                "daily_cost_inr": daily_cost,
            }
        )

    monthly_cost = total_daily_cost * Decimal(days)
    displayed_daily_cost = total_daily_cost.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
    displayed_monthly_cost = monthly_cost.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
    avg_cost_per_chat = (
        total_daily_cost / Decimal(daily_chats) if daily_chats > 0 else Decimal("0")
    )

    return {
        "modeled_academic_projection": True,
        "daily_chats": Decimal(daily_chats),
        "days": days,
        "input_price_per_million_inr": in_price,
        "output_price_per_million_inr": out_price,
        "total_daily_input_tokens": total_daily_input_tokens,
        "total_daily_output_tokens": total_daily_output_tokens,
        "total_daily_input_cost_inr": total_daily_input_cost,
        "total_daily_output_cost_inr": total_daily_output_cost,
        "total_daily_cost_inr": total_daily_cost,
        "displayed_daily_cost_inr": displayed_daily_cost,
        "monthly_cost_inr": monthly_cost,
        "displayed_monthly_cost_inr": displayed_monthly_cost,
        "average_cost_per_chat_inr": avg_cost_per_chat,
        "rows": cost_rows,
        "assumptions_note": (
            "Modeled academic LLM token costs using Case Study 33 pricing (INR 40/1M input, "
            "INR 120/1M output). No separate LLM token budget is specified for human approval review."
        ),
    }
