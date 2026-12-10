# Human-in-the-Loop (HITL) Approval Architecture — Phase 5

## 1. Why Human Approval Is Required

Under Case Study 33's mandatory business rules:
- Eligible refunds **up to and including INR 2,000** (`70%` of refund volume) may be processed automatically.
- Eligible refunds **strictly above INR 2,000** (`30%` of refund volume) require **explicit human approval** before any refund is recorded.

In ShopKart's legacy single-prompt chatbot, prompt injection or model hallucination could bypass refund limits. Phase 5 eliminates that risk by combining **genuine LangGraph `interrupt()` / `Command(resume=...)` suspension**, **persistent SQLite checkpoints (`SqliteSaver`)**, **operator-side persistent approval records (`approval_service.py`)**, and **execution-time database verification (`process_refund_node`)**.

---

## 2. Actual LangGraph Interrupt & Resume Mechanism

- **APIs Used:** `from langgraph.types import interrupt, Command` and `from langgraph.checkpoint.sqlite import SqliteSaver`.
- **No Fake Pauses:** The workflow never uses `input()`, `time.sleep()`, or manual while-loops to imitate suspension. When `human_approval_node` calls `interrupt(payload)`, LangGraph halts graph execution immediately, persists the exact graph checkpoint to `data/shopkart_checkpoints.db` (or a test checkpoint DB), and returns an `__interrupt__` event without executing `respond` or `process_refund`.
- **Thread ID Purpose:** Every workflow receives a unique `thread_id` (e.g., `thread-f301a2bff1ef`) passed in `config={"configurable": {"thread_id": thread_id}}`. This ties together the LangGraph checkpoint, the SQLite `refund_requests` row (`UNIQUE(thread_id)`), the `approvals` decision, and the `audit_logs` trail—allowing resumption even after closing and reopening the database and checkpointer connections.

---

## 3. Interruption Payload Structure

Produced by `human_approval_node` in `nodes.py`:

```python
{
    "request_id": "REQ-3A20CD6FD8",
    "thread_id": "thread-f301a2bff1ef",
    "order_id": "ORD-1004",
    "refund_amount": 3499.0,
    "refund_amount_inr": "3499.00",
    "reason": "Refund exceeds INR 2000",
    "status": "pending",
    "customer_message": "Your refund request for INR 3,499 requires human approval and is currently pending."
}
```

---

## 4. Operator Decision Validation (`approval_service.py`)

Reviewer decisions are recorded through separate operator-side functions (`get_pending_approvals`, `approve_refund_request`, `reject_refund_request`), never through the customer chat classifier:

- Validates that `request_id` exists and has `request_status == 'pending_approval'`.
- Validates that `reviewer_id` and `reviewer_reason` are non-empty.
- Verifies that `order_id`, `thread_id`, and exact `amount_paise` match authoritative SQLite records.
- Verifies the order has not already been refunded.
- Rejects repeated approval attempts via `UNIQUE(request_id)` on `approvals` and transaction checks.
- Marks `approvals.consumed = 1` inside the atomic refund transaction so a consumed approval can never be replayed.

---

## 5. Approval, Rejection, and Failure Routes

When `resume_support_graph(compiled_graph, thread_id=..., decision_payload=...)` invokes `Command(resume=decision_payload)`:

1. **Pre-Resume Guard:** `resume_support_graph` inspects `compiled_graph.get_state(...)` and blocks invalid/unknown `thread_id`s (`status="invalid_thread_id"`) and already-completed threads (`status="not_interrupted"`).
2. **Idempotent Node Re-entry:** LangGraph re-runs `human_approval_node` from line 1. Because `database.get_or_create_refund_request()` is idempotent on `thread_id`, it returns the existing request without creating duplicate rows or duplicate audit entries, and `interrupt()` immediately returns `decision_payload`.
3. **Persistent Validation:** `human_approval_node` ignores unbacked `{"approved": True}` payloads and calls `approval_service.validate_approval()` directly against SQLite.
4. **Routing Outcomes (`route_after_human_approval`):**
   - **Valid persistent approval** → `human_approval → process_refund → respond → END` (`process_refund` independently re-validates SQLite order eligibility, amount, and unconsumed approval before recording the simulated refund).
   - **Valid persistent rejection** → `human_approval → respond → END` (no refund recorded; order remains unrefunded).
   - **Invalid, forged, or mismatched decision** → `human_approval → escalate_human → respond → END` (`invalid_approval_blocked` logged; no refund recorded).

---

## 6. Idempotency & Crash Recovery

- **Before `interrupt()`:** `refund_requests.thread_id` is `UNIQUE`; re-entering `human_approval` on resume never duplicates requests or audit events.
- **At Refund Execution:** `refunds.order_id` and `refunds.request_id` are both `UNIQUE`, and `record_simulated_refund_transaction()` runs inside `BEGIN IMMEDIATE`.
  - If two requests or two concurrent threads attempt to refund the same order, strictly one succeeds and the second is blocked (`duplicate_refund_blocked`).
  - If a simulated refund transaction committed in SQLite before a crash prevented the LangGraph checkpoint from advancing, a retry recognizes the existing `refunds` row for the same `request_id` (`status="already_completed_for_request"`) without creating a second payout.

---

## 7. Actual Demonstration Results (`reference_date="2026-12-10"`)

### Console Demo (`demo_hitl.py` — Offline Mode, Isolated Temp DB)
- **Demo A (`ORD-1004`, INR 3,499, Approved after simulated restart):**
  - Initial run: `classify_intent → refund_policy → [INTERRUPT]` (`REQ-3A20CD6FD8`, pending).
  - Reopened fresh DB & checkpointer connections; operator approved (`APR-1205280C3F`).
  - Resumed run: `human_approval → process_refund → respond → END` (`SIM-REF-D7B7998380`, `refund_status=processed`, `payment_status=refunded`, `is_simulated=True`).
- **Demo B (`ORD-1003`, INR 2,001, Rejected):**
  - Initial run: `classify_intent → refund_policy → [INTERRUPT]` (`REQ-C08E8FD1AF`, pending).
  - Operator rejected (`APR-4A85122D0F`).
  - Resumed run: `human_approval → respond → END` (`refund_status=none`, `refund_record=None`).

### Live Gemini HITL Verification (`gemini-3.5-flash-lite`)
- **Step 1 (Initial Live Request `"I want my money back for ORD-1004."`):** `interrupted=True`, `executed_nodes=['classify_intent', 'refund_policy']`, `intent='refund'`, `confidence=0.95`.
- **Step 2 (Operator Approved + Restart + Resume):** `executed_nodes=['human_approval', 'process_refund', 'respond']` (classification NOT restarted), `workflow_status='refund_processed_simulated'`, `tx='SIM-REF-6BFBB3DD43'`.

---

## 8. Prototype Security Limitations

- **No Production Reviewer Authentication / RBAC:** Entering a `reviewer_id` string identifies the operator for academic auditability only; it is **not** production identity authentication or access control. The trusted operator boundary is an architectural assumption of this prototype.
- **Simulated Refunds Only:** All transactions set `is_simulated = 1` and `transaction_status = 'simulated_completed'`. No real payment gateway or money transfer exists.
- **No Real Customer Authentication:** Order lookups use fictional customer records seeded from `data/orders.json`.
