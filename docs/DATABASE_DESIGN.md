# Database Design — ShopKart SQLite Persistence (Phase 5)

## 1. Storage Architecture Overview

ShopKart uses two local SQLite databases (both excluded from Git via `.gitignore`):

1. **Application Database (`data/shopkart.db` by default; temporary paths in tests):** Managed by `database.py` using Python's built-in `sqlite3` module with `PRAGMA foreign_keys = ON` enforced on every connection.
2. **Checkpoint Database (`data/shopkart_checkpoints.db` by default; temporary paths in tests):** Managed by LangGraph's official `SqliteSaver` (`langgraph-checkpoint-sqlite==3.1.3`) to persist graph checkpoints across `interrupt()` and `Command(resume=...)` restarts.

Separating application business tables from LangGraph internal checkpoint tables keeps schema design clean, prevents accidental coupling, and simplifies audit inspection.

---

## 2. Entity-Relationship Diagram

```mermaid
erDiagram
    orders ||--o{ refund_requests : "has requests"
    orders ||--o| refunds : "at most one simulated refund"
    refund_requests ||--o| approvals : "at most one decision"
    refund_requests ||--o| refunds : "at most one transaction"

    orders {
        TEXT order_id PK
        TEXT customer_id
        TEXT product_id
        TEXT product_name
        INTEGER amount_paise
        TEXT order_status
        TEXT payment_status
        TEXT order_date
        TEXT delivery_date
        TEXT refund_status
    }

    refund_requests {
        TEXT request_id PK
        TEXT thread_id UK
        TEXT order_id FK
        INTEGER verified_amount_paise
        TEXT eligibility_outcome
        INTEGER approval_required
        TEXT request_status
        TEXT created_at
        TEXT updated_at
    }

    approvals {
        TEXT approval_id PK
        TEXT request_id FK_UK
        TEXT decision
        TEXT reviewer_id
        TEXT reviewer_reason
        INTEGER consumed
        TEXT decided_at
    }

    refunds {
        TEXT transaction_id PK
        TEXT request_id FK_UK
        TEXT order_id FK_UK
        INTEGER verified_amount_paise
        TEXT processing_mode
        TEXT transaction_status
        INTEGER is_simulated
        TEXT created_at
    }

    audit_logs {
        INTEGER log_id PK
        TEXT event_type
        TEXT thread_id
        TEXT request_id
        TEXT order_id
        TEXT actor
        TEXT details
        TEXT created_at
    }
```

---

## 3. Table Definitions & Constraints (`database.py`)

| Table | Primary Key | Foreign Keys | Unique Constraints | Key `CHECK` Constraints & Purpose |
|---|---|---|---|---|
| `orders` | `order_id` | — | `order_id` | `amount_paise >= 0`. Authoritative mutable store for orders, payment status, and refund status seeded from `data/orders.json`. `customer_id` is stored internally only and omitted from customer-facing responses. |
| `refund_requests` | `request_id` | `order_id → orders(order_id)` | `thread_id` | `verified_amount_paise >= 0`, `approval_required IN (0, 1)`, valid `request_status` enum. `UNIQUE(thread_id)` ensures idempotent re-entry before `interrupt()`. |
| `approvals` | `approval_id` | `request_id → refund_requests(request_id)` | `request_id` | `decision IN ('approved', 'rejected')`, non-empty `reviewer_id` & `reviewer_reason`, `consumed IN (0, 1)`. Guarantees at most one reviewer decision per request and blocks approval replay after consumption. |
| `refunds` | `transaction_id` | `request_id → refund_requests(request_id)`, `order_id → orders(order_id)` | `request_id`, `order_id` | `verified_amount_paise >= 0`, `processing_mode IN ('automatic', 'human_approved')`, `transaction_status = 'simulated_completed'`, `is_simulated = 1`. Guarantees **at most one simulated full-order refund per order**. |
| `audit_logs` | `log_id` (`AUTOINCREMENT`) | *(logical links via `thread_id`, `request_id`, `order_id` so rejected unknown-ID attempts can also be logged)* | — | Append-only operational trail for `refund_request_created`, `human_approval_requested`, `human_approval_accepted`, `human_approval_rejected`, `refund_recorded`, `duplicate_refund_blocked`, and `invalid_approval_blocked`. |

---

## 4. Exact Monetary Representation

All monetary columns (`amount_paise`, `verified_amount_paise`) are stored as **exact integer paise** (`1 INR = 100 paise`) converted via Python `Decimal` (`rupees_to_paise()` / `paise_to_decimal()`):
- `INR 1,999.00` → `199900`
- `INR 2,000.00` → `200000`
- `INR 2,001.00` → `200100`
- `INR 3,499.00` → `349900`

This eliminates floating-point rounding drift in boundary comparisons and persistence.

---

## 5. Idempotent Seed Data Initialization

`init_database(db_path)` reads `data/orders.json` (leaving the JSON file completely unmodified as seed data) and inserts all 14 fictional orders using `INSERT OR IGNORE INTO orders (...)`:
- First run inserts all 14 orders (preserving existing refunded orders `ORD-1012`, `ORD-1013` and unpaid order `ORD-1014`).
- Subsequent runs insert `0` rows and never overwrite orders whose `refund_status` or `payment_status` was updated by simulated refunds in SQLite.
- Products (`data/products.json`) and refund policies (`data/refund_policy.json`) remain read-only JSON knowledge bases.

---

## 6. Atomic Transactions & Duplicate Refund Prevention

`record_simulated_refund_transaction()` executes inside `BEGIN IMMEDIATE`:
1. Acquires a serialized SQLite write lock to block concurrent double-refund races.
2. Checks `refunds.request_id` for crash-recovery idempotency (returns the existing completed transaction if this exact request already finished).
3. Verifies `orders.refund_status != 'processed'`, `orders.payment_status == 'paid'`, exact `amount_paise`, and (for `> 200000` paise) an unconsumed `approved` row in `approvals`.
4. Atomically inserts the `refunds` row, marks `approvals.consumed = 1` (if human-approved), updates `orders` (`refund_status = 'processed'`, `payment_status = 'refunded'`), updates `refund_requests` (`request_status = 'completed'`), and writes `refund_recorded` to `audit_logs`.
5. If any step raises an exception (verified via `_fail_after_refund_insert=True` in `tests/test_database.py`), `conn.rollback()` reverts every change atomically so an order is never marked refunded without a matching `refunds` record.
