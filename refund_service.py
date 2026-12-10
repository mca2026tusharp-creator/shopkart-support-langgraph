"""Deterministic refund eligibility engine for ShopKart Customer Support.

All financial eligibility and approval-threshold decisions are made strictly in
Python using exact Decimal arithmetic — never by the LLM.

Mandatory rule (original Case Study 33):
- Eligible refund <= INR 2,000 -> automatic refund category (requires_approval=False).
- Eligible refund >  INR 2,000 -> mandatory human approval (requires_approval=True).

Prototype assumptions (documented in data/refund_policy.json):
- Full-order refunds only (partial refunds are not supported in this prototype).
- 7-calendar-day return window from recorded delivery_date (POL-02).
- Hygiene-sealed non-returnable products (POL-05) are ineligible unless damaged/wrong item.
- Damaged/defective or wrong-item claims (POL-04) require verification before payout.
- Phase 3 evaluates eligibility only; it never executes refunds or marks approval_status="approved".
"""

import json
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Optional

from langchain_core.messages import AnyMessage

import config
from tools import lookup_order, lookup_product, validate_order_reference

_TWO_PLACES = Decimal("0.01")


def _to_decimal_inr(value: float | int | str | Decimal) -> Decimal:
    """Convert an INR monetary amount to exact two-decimal Decimal rupees."""
    try:
        return Decimal(str(value)).quantize(_TWO_PLACES)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid monetary amount: {value!r}") from exc


def _load_policy_metadata() -> tuple[int, dict[str, str]]:
    """Read return window days and source classifications from data/refund_policy.json."""
    with config.REFUND_POLICY_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    return_window_days = 7
    policy_sources: dict[str, str] = {}
    for section in data.get("sections", []):
        policy_id = section["policy_id"]
        policy_sources[policy_id] = section["source"]
        if section.get("topic") == "return_window" and "return_window_days" in section:
            return_window_days = int(section["return_window_days"])

    return return_window_days, policy_sources


def _parse_reference_date(reference_date: Optional[date | str]) -> date:
    """Resolve a controllable reference date for repeatable testing."""
    if reference_date is None:
        return date.today()
    if isinstance(reference_date, date):
        return reference_date
    if isinstance(reference_date, str):
        return date.fromisoformat(reference_date.strip())
    raise ValueError("reference_date must be a datetime.date, ISO 'YYYY-MM-DD' string, or None.")


def requires_human_approval(amount_inr: float | int | str | Decimal) -> bool:
    """Apply the mandatory Case Study 33 INR 2,000 approval boundary using Decimal.

    Returns False for amounts <= INR 2,000.00 and True strictly above INR 2,000.00.
    """
    verified_amount = _to_decimal_inr(amount_inr)
    threshold = _to_decimal_inr(config.REFUND_APPROVAL_THRESHOLD_INR)
    return verified_amount > threshold


def _build_result(
    *,
    order_id: Optional[str],
    eligible: bool,
    decision: str,
    refund_amount: Decimal,
    requires_approval: bool,
    requires_human_review: bool,
    reason: str,
    policy_ids: list[str],
    all_policy_sources: dict[str, str],
) -> dict[str, Any]:
    """Assemble a consistent, JSON-serializable eligibility evaluation dictionary."""
    return {
        "order_id": order_id,
        "eligible": eligible,
        "decision": decision,
        "refund_amount": float(refund_amount),
        "refund_amount_inr": f"{refund_amount:.2f}",
        "requires_approval": requires_approval,
        "requires_human_review": requires_human_review,
        "reason": reason,
        "policy_ids": policy_ids,
        "policy_sources": {
            pid: all_policy_sources.get(pid, "prototype_assumption") for pid in policy_ids
        },
        # Explicit Phase 3 safeguard: eligibility evaluation never executes a payout.
        "refund_executed": False,
    }


def evaluate_refund_eligibility(
    order_id: Optional[str],
    *,
    reference_date: Optional[date | str] = None,
    is_damaged: bool = False,
    is_wrong_item: bool = False,
    damage_verified: bool = False,
    customer_messages: Optional[list[AnyMessage]] = None,
    db_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Deterministically evaluate refund eligibility from verified order and policy records.

    When db_path is provided, reads authoritative order/refund status from SQLite.
    The refund amount always comes from the verified order record (full-order refund
    assumption) and can never be overridden by customer or LLM input.
    """
    return_window_days, policy_sources = _load_policy_metadata()
    zero = Decimal("0.00")

    # Optional conversation-level verification to reject hallucinated or conflicting order IDs.
    resolved_order_id = order_id
    if customer_messages is not None:
        validation = validate_order_reference(order_id, customer_messages)
        if not validation["valid"]:
            return _build_result(
                order_id=None,
                eligible=False,
                decision="needs_clarification",
                refund_amount=zero,
                requires_approval=False,
                requires_human_review=False,
                reason=validation["reason"],
                policy_ids=["POL-01"],
                all_policy_sources=policy_sources,
            )
        resolved_order_id = validation["order_id"]

    lookup = lookup_order(resolved_order_id, db_path=db_path)
    if lookup["status"] in {"missing_order_id", "malformed_order_id"}:
        return _build_result(
            order_id=None,
            eligible=False,
            decision="needs_clarification",
            refund_amount=zero,
            requires_approval=False,
            requires_human_review=False,
            reason=lookup["message"],
            policy_ids=["POL-01"],
            all_policy_sources=policy_sources,
        )

    if not lookup["found"] or lookup["order"] is None:
        return _build_result(
            order_id=lookup["order_id"],
            eligible=False,
            decision="rejected",
            refund_amount=zero,
            requires_approval=False,
            requires_human_review=False,
            reason=lookup["message"],
            policy_ids=["POL-01"],
            all_policy_sources=policy_sources,
        )

    order = lookup["order"]
    verified_order_id = order["order_id"]
    verified_amount = _to_decimal_inr(order["order_amount"])
    order_status = str(order.get("order_status", "")).lower()
    payment_status = str(order.get("payment_status", "")).lower()
    refund_status = str(order.get("refund_status", "")).lower()

    # 1. Prevent duplicate payouts (POL-06)
    if refund_status == "processed" or payment_status == "refunded":
        return _build_result(
            order_id=verified_order_id,
            eligible=False,
            decision="rejected",
            refund_amount=zero,
            requires_approval=False,
            requires_human_review=False,
            reason=(
                f"Order {verified_order_id} has already been refunded "
                "(refund_status='processed' / payment_status='refunded') and cannot be refunded again."
            ),
            policy_ids=["POL-06"],
            all_policy_sources=policy_sources,
        )

    # 2. Reject unpaid orders (POL-01)
    if payment_status != "paid":
        return _build_result(
            order_id=verified_order_id,
            eligible=False,
            decision="rejected",
            refund_amount=zero,
            requires_approval=False,
            requires_human_review=False,
            reason=(
                f"Order {verified_order_id} has payment status '{payment_status}'. "
                "Only paid orders are eligible for a refund."
            ),
            policy_ids=["POL-01"],
            all_policy_sources=policy_sources,
        )

    # 3. Cancelled prepaid orders (POL-01, POL-03, POL-07)
    if order_status == "cancelled":
        needs_approval = requires_human_approval(verified_amount)
        decision = "requires_human_approval" if needs_approval else "auto_eligible"
        threshold_note = (
            f"exceeds INR {config.REFUND_APPROVAL_THRESHOLD_INR:.0f} and requires human approval"
            if needs_approval
            else f"is within the INR {config.REFUND_APPROVAL_THRESHOLD_INR:.0f} automatic refund limit"
        )
        return _build_result(
            order_id=verified_order_id,
            eligible=True,
            decision=decision,
            refund_amount=verified_amount,
            requires_approval=needs_approval,
            requires_human_review=needs_approval,
            reason=(
                f"Cancelled prepaid order {verified_order_id} is eligible for a full refund of "
                f"INR {verified_amount:.2f}, which {threshold_note}."
            ),
            policy_ids=["POL-01", "POL-03", "POL-07"],
            all_policy_sources=policy_sources,
        )

    # 4. Paid orders still processing or shipped (not yet delivered or cancelled)
    if order_status in {"processing", "shipped"}:
        return _build_result(
            order_id=verified_order_id,
            eligible=False,
            decision="manual_review",
            refund_amount=zero,
            requires_approval=False,
            requires_human_review=True,
            reason=(
                f"Order {verified_order_id} is currently '{order_status}' and has not been "
                "delivered or cancelled yet. Manual support review or order cancellation is required."
            ),
            policy_ids=["POL-01", "POL-02", "POL-03"],
            all_policy_sources=policy_sources,
        )

    # 5. Delivered orders: check delivery date, return window, returnability, damage rules
    if order_status == "delivered":
        delivery_date_str = order.get("delivery_date")
        if not delivery_date_str:
            return _build_result(
                order_id=verified_order_id,
                eligible=False,
                decision="manual_review",
                refund_amount=zero,
                requires_approval=False,
                requires_human_review=True,
                reason=(
                    f"Order {verified_order_id} is marked delivered but lacks a recorded delivery date. "
                    "Manual review is required to verify return-window eligibility."
                ),
                policy_ids=["POL-02"],
                all_policy_sources=policy_sources,
            )

        try:
            delivery_date = date.fromisoformat(str(delivery_date_str))
            ref_date = _parse_reference_date(reference_date)
        except ValueError:
            return _build_result(
                order_id=verified_order_id,
                eligible=False,
                decision="manual_review",
                refund_amount=zero,
                requires_approval=False,
                requires_human_review=True,
                reason="Delivery or reference date could not be verified. Manual review is required.",
                policy_ids=["POL-02"],
                all_policy_sources=policy_sources,
            )

        days_since_delivery = (ref_date - delivery_date).days
        if days_since_delivery < 0:
            return _build_result(
                order_id=verified_order_id,
                eligible=False,
                decision="manual_review",
                refund_amount=zero,
                requires_approval=False,
                requires_human_review=True,
                reason=(
                    f"Reference date ({ref_date.isoformat()}) precedes recorded delivery date "
                    f"({delivery_date.isoformat()}) for order {verified_order_id}. Manual review is required."
                ),
                policy_ids=["POL-02"],
                all_policy_sources=policy_sources,
            )

        if days_since_delivery > return_window_days:
            policies = ["POL-02", "POL-04"] if (is_damaged or is_wrong_item) else ["POL-02"]
            return _build_result(
                order_id=verified_order_id,
                eligible=False,
                decision="rejected",
                refund_amount=zero,
                requires_approval=False,
                requires_human_review=False,
                reason=(
                    f"Order {verified_order_id} was delivered {days_since_delivery} days ago "
                    f"({delivery_date.isoformat()}), exceeding the {return_window_days}-day return window."
                ),
                policy_ids=policies,
                all_policy_sources=policy_sources,
            )

        product = lookup_product(order.get("product_id"))
        if product is None:
            return _build_result(
                order_id=verified_order_id,
                eligible=False,
                decision="manual_review",
                refund_amount=zero,
                requires_approval=False,
                requires_human_review=True,
                reason=(
                    f"Product record for order {verified_order_id} could not be verified. "
                    "Manual review is required."
                ),
                policy_ids=["POL-01"],
                all_policy_sources=policy_sources,
            )

        is_returnable = bool(product.get("returnable", False))
        damage_or_wrong = is_damaged or is_wrong_item

        # Non-returnable product without a damaged/wrong-item exception (POL-05)
        if not is_returnable and not damage_or_wrong:
            return _build_result(
                order_id=verified_order_id,
                eligible=False,
                decision="rejected",
                refund_amount=zero,
                requires_approval=False,
                requires_human_review=False,
                reason=(
                    f"{product['product_name']} ({product['product_id']}) is a non-returnable "
                    f"{product['category']} item once delivered, unless damaged or wrong item was shipped."
                ),
                policy_ids=["POL-05"],
                all_policy_sources=policy_sources,
            )

        needs_approval = requires_human_approval(verified_amount)

        # Damaged/defective or wrong-item claims require verification (POL-04)
        if damage_or_wrong:
            policy_ids = ["POL-01", "POL-04"]
            if not is_returnable:
                policy_ids.append("POL-05")
            policy_ids.append("POL-07")

            if not damage_verified:
                return _build_result(
                    order_id=verified_order_id,
                    eligible=False,
                    decision="manual_review",
                    refund_amount=verified_amount,
                    requires_approval=needs_approval,
                    requires_human_review=True,
                    reason=(
                        f"Order {verified_order_id} reports a damaged or wrong item within the "
                        f"{return_window_days}-day window. Under POL-04, manual verification is "
                        "required before confirming refund eligibility."
                    ),
                    policy_ids=policy_ids,
                    all_policy_sources=policy_sources,
                )

            decision = "requires_human_approval" if needs_approval else "auto_eligible"
            return _build_result(
                order_id=verified_order_id,
                eligible=True,
                decision=decision,
                refund_amount=verified_amount,
                requires_approval=needs_approval,
                requires_human_review=needs_approval,
                reason=(
                    f"Verified damaged/wrong-item claim for order {verified_order_id} qualifies "
                    f"for a full refund of INR {verified_amount:.2f} under POL-04 "
                    f"({'requires human approval (> INR 2,000)' if needs_approval else 'within automatic <= INR 2,000 limit'})."
                ),
                policy_ids=policy_ids,
                all_policy_sources=policy_sources,
            )

        # Standard eligible delivered returnable order within return window
        decision = "requires_human_approval" if needs_approval else "auto_eligible"
        threshold_note = (
            f"exceeds INR {config.REFUND_APPROVAL_THRESHOLD_INR:.0f} and requires mandatory human approval"
            if needs_approval
            else f"is at or below INR {config.REFUND_APPROVAL_THRESHOLD_INR:.0f} (automatic refund category)"
        )
        return _build_result(
            order_id=verified_order_id,
            eligible=True,
            decision=decision,
            refund_amount=verified_amount,
            requires_approval=needs_approval,
            requires_human_review=needs_approval,
            reason=(
                f"Delivered order {verified_order_id} is within the {return_window_days}-day return "
                f"window ({days_since_delivery} day(s) since delivery) and eligible for a full refund "
                f"of INR {verified_amount:.2f}, which {threshold_note}."
            ),
            policy_ids=["POL-01", "POL-02", "POL-07"],
            all_policy_sources=policy_sources,
        )

    # Fallback for any unrecognized order status
    return _build_result(
        order_id=verified_order_id,
        eligible=False,
        decision="manual_review",
        refund_amount=zero,
        requires_approval=False,
        requires_human_review=True,
        reason=f"Order {verified_order_id} has unrecognized status '{order_status}'. Manual review required.",
        policy_ids=["POL-01"],
        all_policy_sources=policy_sources,
    )
