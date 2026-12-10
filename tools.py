"""Order lookup and order-reference validation tools for ShopKart Customer Support.

All lookups are strictly read-only against the fictional JSON datasets in data/.
Prototype limitation: real customer authentication is not implemented in this
academic prototype; fictional customer_id values are omitted from customer-facing
order responses.
"""

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.tools import tool

import config
import database

# Valid ShopKart order identifier format, e.g., ORD-1001.
_ORDER_ID_EXACT_PATTERN = re.compile(r"^ORD-\d+$", re.IGNORECASE)
_ORDER_ID_SEARCH_PATTERN = re.compile(r"\bORD-\d+\b", re.IGNORECASE)

# Fields safe to return in order lookup responses (omits internal customer_id).
_PUBLIC_ORDER_FIELDS: tuple[str, ...] = (
    "order_id",
    "product_id",
    "product_name",
    "order_amount",
    "order_status",
    "payment_status",
    "order_date",
    "delivery_date",
    "refund_status",
)


def _load_orders() -> list[dict[str, Any]]:
    """Read fictional order records from disk without mutating the source file."""
    with config.ORDERS_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)
    return deepcopy(data)


def _load_products() -> list[dict[str, Any]]:
    """Read fictional product records from disk without mutating the source file."""
    with config.PRODUCTS_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)
    return deepcopy(data)


def normalize_order_id(order_id: Optional[str]) -> Optional[str]:
    """Normalize a valid ShopKart order ID to uppercase (e.g., 'ord-1001' -> 'ORD-1001').

    Returns None when the value is missing, not a string, or does not match ORD-<digits>.
    """
    if not isinstance(order_id, str):
        return None
    cleaned = order_id.strip()
    if not cleaned:
        return None
    if not _ORDER_ID_EXACT_PATTERN.match(cleaned):
        return None
    return cleaned.upper()


def extract_order_ids_from_messages(messages: list[AnyMessage]) -> list[str]:
    """Extract unique normalized order IDs explicitly written by the customer.

    Scans only HumanMessage turns so assistant replies or system text cannot
    silently inject order identifiers.
    """
    found_ids: list[str] = []
    seen: set[str] = set()
    for message in messages:
        if isinstance(message, HumanMessage) and isinstance(message.content, str):
            for match in _ORDER_ID_SEARCH_PATTERN.findall(message.content):
                normalized = match.upper()
                if normalized not in seen:
                    seen.add(normalized)
                    found_ids.append(normalized)
    return found_ids


def _latest_customer_selection_after_clarification(
    messages: list[AnyMessage],
) -> Optional[str]:
    """Return a single clear order ID when the customer answered an order clarification prompt.

    Only resolves prior ambiguity when:
    1. An assistant message explicitly asked the customer to clarify their order ID, AND
    2. The latest customer message after that prompt names exactly one valid order ID.
    """
    last_human_idx: Optional[int] = None
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            last_human_idx = idx
            break

    if last_human_idx is None or last_human_idx == 0:
        return None

    prior_ai_asked_clarification = False
    for idx in range(last_human_idx - 1, -1, -1):
        msg = messages[idx]
        if isinstance(msg, AIMessage) and isinstance(msg.content, str):
            lowered = msg.content.lower()
            if "clarify" in lowered and "order id" in lowered:
                prior_ai_asked_clarification = True
            break

    if not prior_ai_asked_clarification:
        return None

    latest_text = messages[last_human_idx].content
    if not isinstance(latest_text, str):
        return None

    latest_ids = list(dict.fromkeys(m.upper() for m in _ORDER_ID_SEARCH_PATTERN.findall(latest_text)))
    if len(latest_ids) == 1:
        return latest_ids[0]
    return None


def validate_order_reference(
    extracted_order_id: Optional[str],
    messages: list[AnyMessage],
) -> dict[str, Any]:
    """Verify that an LLM-extracted order ID is grounded in customer messages.

    Prevents trusting hallucinated order IDs returned by Gemini and requests
    clarification whenever multiple conflicting order IDs appear in the chat.
    If the customer responds to a clarification prompt with a single clear order ID,
    that latest selection resolves the prior ambiguity.
    """
    customer_order_ids = extract_order_ids_from_messages(messages)

    if len(customer_order_ids) > 1:
        clarified_id = _latest_customer_selection_after_clarification(messages)
        if clarified_id is not None:
            normalized_extracted = (
                normalize_order_id(str(extracted_order_id))
                if extracted_order_id is not None and str(extracted_order_id).strip()
                else None
            )
            if normalized_extracted is None or normalized_extracted == clarified_id:
                return {
                    "valid": True,
                    "status": "verified_after_clarification",
                    "order_id": clarified_id,
                    "mentioned_order_ids": customer_order_ids,
                    "needs_clarification": False,
                    "reason": (
                        f"Customer clarified order ID {clarified_id} in their latest message."
                    ),
                }
            return {
                "valid": False,
                "status": "ungrounded_order_id",
                "order_id": None,
                "mentioned_order_ids": customer_order_ids,
                "needs_clarification": True,
                "reason": (
                    f"Extracted order ID ({normalized_extracted}) does not match the "
                    f"customer's clarified order ID ({clarified_id})."
                ),
            }

        return {
            "valid": False,
            "status": "ambiguous_multiple_orders",
            "order_id": None,
            "mentioned_order_ids": customer_order_ids,
            "needs_clarification": True,
            "reason": (
                f"Multiple order IDs were mentioned ({', '.join(customer_order_ids)}). "
                "Please clarify which single order ID you need help with."
            ),
        }

    normalized_extracted: Optional[str] = None
    if extracted_order_id is not None and str(extracted_order_id).strip():
        normalized_extracted = normalize_order_id(str(extracted_order_id))
        if normalized_extracted is None:
            return {
                "valid": False,
                "status": "malformed_order_id",
                "order_id": None,
                "mentioned_order_ids": customer_order_ids,
                "needs_clarification": True,
                "reason": "The provided order ID format is invalid. Expected format like ORD-1001.",
            }

    if not customer_order_ids:
        if normalized_extracted is not None:
            return {
                "valid": False,
                "status": "ungrounded_order_id",
                "order_id": None,
                "mentioned_order_ids": [],
                "needs_clarification": True,
                "reason": (
                    f"Order ID {normalized_extracted} was not provided by the customer "
                    "in the conversation context and was rejected."
                ),
            }
        return {
            "valid": False,
            "status": "missing_order_id",
            "order_id": None,
            "mentioned_order_ids": [],
            "needs_clarification": True,
            "reason": "No order ID was provided. Please share your ShopKart order ID (e.g., ORD-1001).",
        }

    customer_only_id = customer_order_ids[0]
    if normalized_extracted is not None and normalized_extracted != customer_only_id:
        return {
            "valid": False,
            "status": "ungrounded_order_id",
            "order_id": None,
            "mentioned_order_ids": customer_order_ids,
            "needs_clarification": True,
            "reason": (
                f"Extracted order ID ({normalized_extracted}) does not match the "
                f"customer-provided order ID ({customer_only_id})."
            ),
        }

    return {
        "valid": True,
        "status": "verified",
        "order_id": customer_only_id,
        "mentioned_order_ids": customer_order_ids,
        "needs_clarification": False,
        "reason": f"Order ID {customer_only_id} verified in customer conversation context.",
    }


def lookup_order(
    order_id: Optional[str],
    *,
    db_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Look up a verified ShopKart order by order ID.

    When db_path is provided (transactional Phase 5+ workflow), reads authoritatively
    from SQLite so live refund_status and payment_status updates are reflected.
    When db_path is None, reads data/orders.json in read-only mode for backward-compatible
    standalone tests. Never modifies orders.json and never exposes customer_id.
    """
    if order_id is None or (isinstance(order_id, str) and not order_id.strip()):
        return {
            "found": False,
            "status": "missing_order_id",
            "order_id": None,
            "order": None,
            "message": "Order ID is required to look up an order (for example, ORD-1001).",
        }

    normalized = normalize_order_id(order_id)
    if normalized is None:
        return {
            "found": False,
            "status": "malformed_order_id",
            "order_id": None,
            "order": None,
            "message": "Invalid order ID format. ShopKart order IDs look like ORD-1001.",
        }

    if db_path is not None:
        db_record = database.get_order_by_id(
            normalized, include_internal=False, db_path=db_path
        )
        if db_record is not None:
            sanitized_order = {field: db_record.get(field) for field in _PUBLIC_ORDER_FIELDS}
            sanitized_order["amount_paise"] = db_record["amount_paise"]
            return {
                "found": True,
                "status": "found",
                "order_id": normalized,
                "order": sanitized_order,
                "message": (
                    f"Order {normalized} ({sanitized_order['product_name']}) is currently "
                    f"'{sanitized_order['order_status']}' (payment: {sanitized_order['payment_status']})."
                ),
            }
        return {
            "found": False,
            "status": "not_found",
            "order_id": normalized,
            "order": None,
            "message": f"No ShopKart order was found with ID {normalized}.",
        }

    for record in _load_orders():
        if str(record.get("order_id", "")).upper() == normalized:
            sanitized_order = {field: record.get(field) for field in _PUBLIC_ORDER_FIELDS}
            return {
                "found": True,
                "status": "found",
                "order_id": normalized,
                "order": sanitized_order,
                "message": (
                    f"Order {normalized} ({sanitized_order['product_name']}) is currently "
                    f"'{sanitized_order['order_status']}' (payment: {sanitized_order['payment_status']})."
                ),
            }

    return {
        "found": False,
        "status": "not_found",
        "order_id": normalized,
        "order": None,
        "message": f"No ShopKart order was found with ID {normalized}.",
    }


def lookup_product(product_id: Optional[str]) -> Optional[dict[str, Any]]:
    """Read-only lookup of a product record by product ID (e.g., PROD-101)."""
    if not isinstance(product_id, str) or not product_id.strip():
        return None
    normalized = product_id.strip().upper()
    for record in _load_products():
        if str(record.get("product_id", "")).upper() == normalized:
            return record
    return None


@tool("lookup_order")
def lookup_order_tool(order_id: str) -> dict[str, Any]:
    """LangChain-compatible order lookup tool for explicit invocation by Phase 4 graph nodes.

    Not bound to the LLM for autonomous tool calling; graph nodes invoke it explicitly
    only after deterministic order-reference validation.
    """
    return lookup_order(order_id)
