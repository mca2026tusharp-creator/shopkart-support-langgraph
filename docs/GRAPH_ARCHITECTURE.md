# LangGraph StateGraph Architecture & Routing — Task 33.2

## 1. Purpose of LangGraph in ShopKart

ShopKart handles 10,000 customer support chats per day. Its previous single-prompt chatbot mixed intent detection, order lookup, policy evaluation, and refund actions inside a single prompt, causing occasional unauthorized refunds and preventing step-by-step testing.

Using LangGraph's `StateGraph` (`graph.py`) replaces the monolithic prompt with:
- **Explicit typed state (`SupportState`)** shared across isolated nodes.
- **Deterministic conditional routing (`routing.py`)** where Python code—not the LLM—enforces confidence thresholds (`< 0.7`), mandatory complaint escalation, and the `INR 2,000` human-approval boundary.
- **Inspectable, streamable execution traces** (`run_support_graph`) recording every executed node and routing decision.
- **Guaranteed termination** on a directed acyclic graph (`START -> ... -> respond -> END`).

---

## 2. Compiled Graph Diagram (Exported Directly via LangGraph `draw_mermaid()`)

Saved in [graph_diagram.mmd](graph_diagram.mmd) directly from `compiled_graph.get_graph().draw_mermaid()`:

```mermaid
graph TD;
	__start__([__start__])
	classify_intent(classify_intent)
	order_status(order_status)
	refund_policy(refund_policy)
	product_rag(product_rag)
	other_help_menu(other_help_menu)
	process_refund(process_refund)
	human_approval(human_approval)
	escalate_human(escalate_human)
	respond(respond)
	__end__([__end__])
	__start__ --> classify_intent;
	classify_intent -.-> escalate_human;
	classify_intent -.-> order_status;
	classify_intent -.-> other_help_menu;
	classify_intent -.-> product_rag;
	classify_intent -.-> refund_policy;
	escalate_human --> respond;
	human_approval -.-> escalate_human;
	human_approval -.-> process_refund;
	human_approval -.-> respond;
	order_status --> respond;
	other_help_menu --> respond;
	process_refund --> respond;
	product_rag --> respond;
	refund_policy -.-> escalate_human;
	refund_policy -.-> human_approval;
	refund_policy -.-> process_refund;
	refund_policy -.-> respond;
	respond --> __end__;
```

> **Phase 5 HITL Update:** `human_approval` now suspends via genuine LangGraph `interrupt()` backed by `SqliteSaver` checkpoints and routes validated persistent approvals to `process_refund`, validated rejections to `respond`, and invalid/forged decisions to `escalate_human`.

---

## 3. Complete Node List & Responsibilities (`nodes.py`)

Seven mandatory Case Study 33 nodes (`1–7`) plus two supporting nodes (`8–9`):

| # | Node Name | Responsibility | State Fields Read | State Fields Written |
|---|---|---|---|---|
| 1 | `classify_intent` | Runs structured Gemini classification (`classifier.py`), resets per-request financial/workflow fields to prevent stale carryover, and enforces `< 0.7` / `complaint` / failure escalation. | `messages`, `retries` | `intent`, `confidence`, `order_id`, `escalate`, `retries` (on transient retry), `refund_amount` (`0.0`), `approval_status` (`"not_required"`), `verified_order`, `retrieved_documents`, `source_ids`, `refund_eligibility`, `response_text`, `handoff_summary`, `workflow_status`, `execution_trace` |
| 2 | `order_status` | Validates customer-provided order reference (`tools.validate_order_reference`) and explicitly invokes `tools.lookup_order` (omitting `customer_id`). | `messages`, `order_id` | `order_id`, `verified_order`, `response_text`, `workflow_status`, `execution_trace` |
| 3 | `refund_policy` | Retrieves refund policy docs (`POL-07` guaranteed), separates informational policy questions from explicit refund requests, validates order ID, and runs deterministic `Decimal` eligibility (`refund_service.py`). | `messages`, `order_id` | `order_id`, `verified_order`, `refund_amount`, `refund_eligibility`, `retrieved_documents`, `source_ids`, `response_text`, `workflow_status`, `execution_trace` |
| 4 | `process_refund` | Guarded simulated refund execution node: re-verifies SQLite order, payment, eligibility, exact paise amount, and (for `> INR 2,000`) unconsumed persistent approval before recording an atomic simulated refund transaction (`is_simulated=1`). | `refund_eligibility`, `order_id`, `refund_request_id`, `thread_id`, `approval_id` | `refund_request_id`, `approval_id`, `refund_transaction_id`, `refund_amount`, `approval_status`, `refund_executed`, `escalate`, `response_text`, `workflow_status`, `execution_trace` |
| 5 | `human_approval` | Genuine LangGraph `interrupt()` node: idempotently creates a pending `refund_requests` row, suspends until `Command(resume=...)`, and validates the reviewer decision directly against SQLite (`approval_service.validate_approval`). | `refund_eligibility`, `order_id`, `thread_id` | `approval_status`, `approval_id`, `refund_request_id`, `refund_amount`, `refund_executed`, `escalate`, `response_text`, `workflow_status`, `execution_trace` |
| 6 | `escalate_human` | Sets `escalate = True` and builds a structured, credential-free `handoff_summary` for human support review (prototype handoff only). | `intent`, `confidence`, `order_id`, `verified_order`, `refund_eligibility`, `approval_status` | `escalate`, `handoff_summary`, `response_text`, `workflow_status`, `execution_trace` |
| 7 | `respond` | Single terminal node that appends exactly one final `AIMessage` to `messages` using verified/grounded `response_text`. | `response_text`, `workflow_status` | `messages`, `response_text`, `workflow_status`, `execution_trace` |
| 8 | `product_rag` | Runs lexical TF-IDF product retrieval (`retrieval.retrieve_products`) and grounded Gemini generation (`generate_grounded_response`), skipping Gemini when no docs match. | `messages` | `retrieved_documents`, `source_ids`, `response_text`, `workflow_status`, `execution_trace` |
| 9 | `other_help_menu` | Returns a static, concise ShopKart help menu without calling Gemini. | *(none)* | `response_text`, `workflow_status`, `execution_trace` |

---

## 4. Normal and Conditional Edges (`graph.py` & `routing.py`)

### Normal Edges
| Source | Target | Purpose |
|---|---|---|
| `START` | `classify_intent` | Entry point for every support request |
| `order_status` | `respond` | Deliver verified order status or clarification |
| `product_rag` | `respond` | Deliver grounded product answer or unavailable notice |
| `other_help_menu` | `respond` | Deliver static help menu |
| `process_refund` | `respond` | Deliver deferred auto-eligible status (or guard block) |
| `escalate_human` | `respond` | Deliver human escalation notice |
| `respond` | `END` | Clean graph termination |

### Conditional Edges
| Routing Point | Source Node | Router Function | Allowed Targets |
|---|---|---|---|
| Routing Point 1 | `classify_intent` | `route_after_classification` | `escalate_human`, `order_status`, `refund_policy`, `product_rag`, `other_help_menu` |
| Routing Point 2 | `refund_policy` | `route_after_refund_policy` | `respond`, `escalate_human`, `process_refund`, `human_approval` |
| Routing Point 3 | `human_approval` | `route_after_human_approval` | `process_refund`, `respond`, `escalate_human` |

---

## 5. Routing Pseudocode (Task 33.2)

```text
FUNCTION route_after_classification(state):
    IF state.escalate == True OR state.intent IS None:
        RETURN "escalate_human"
    IF state.confidence < 0.7:
        RETURN "escalate_human"
    IF state.intent == "complaint":
        RETURN "escalate_human"
    IF state.intent == "order_status":
        RETURN "order_status"
    IF state.intent == "refund":
        RETURN "refund_policy"
    IF state.intent == "product_question":
        RETURN "product_rag"
    IF state.intent == "other":
        RETURN "other_help_menu"
    RETURN "escalate_human"

FUNCTION route_after_refund_policy(state):
    IF state.workflow_status IN {"policy_info_provided", "clarification_required", "refund_rejected"}:
        RETURN "respond"
    IF state.workflow_status == "manual_review_required":
        RETURN "escalate_human"

    eligibility = state.refund_eligibility
    IF eligibility IS NOT valid OR eligibility.eligible == False:
        IF eligibility.decision == "manual_review":
            RETURN "escalate_human"
        RETURN "respond"

    IF Decimal(eligibility.refund_amount_inr) > Decimal("2000.00"):
        RETURN "human_approval"
    ELSE:
        RETURN "process_refund"

FUNCTION route_after_human_approval(state):
    IF state.approval_status == "approved"
       AND state.workflow_status == "approval_verified"
       AND state.approval_id IS NOT None
       AND state.refund_request_id IS NOT None:
        RETURN "process_refund"
    IF state.approval_status == "rejected"
       AND state.workflow_status == "refund_rejected":
        RETURN "respond"
    # Any invalid, unverified, or inconsistent decision escalates safely:
    RETURN "escalate_human"
```

---

## 6. Graph Termination, Execution Scope & Error Handling

- **Guaranteed Termination:** The compiled Phase 4 graph is a strict DAG with zero cycles and a bounded `recursion_limit = 15`. Every path visits 3 or 4 nodes and terminates at `respond -> END`, appending exactly one `AIMessage`.
- **Request Scope:** Phase 4 executes **one support request per invocation**. If prior turns include an assistant order-clarification prompt followed by a single customer-chosen order ID, `tools.validate_order_reference()` resolves that selection cleanly, while `classify_intent_node` resets financial/approval fields (`refund_amount`, `approval_status`, `refund_eligibility`) at every entry so historical approval state can never carry over.
- **Error Handling:** Classifier errors (missing API key, timeout, rate limit, malformed output) return `intent = None`, `confidence = 0.0`, `escalate = True` and route cleanly to `escalate_human -> respond`. RAG skips Gemini whenever retrieval returns empty results.
- **Grounded Response Honesty:** Source-ID validation confirms cited IDs exist in retrieved documents, but does **not** constitute complete factual verification of every generated prose claim. Therefore, all refund eligibility decisions, amounts, and approval statuses are rendered using deterministic Python templates rather than free-form LLM generation.

---

## 7. Phase 5 HITL & Persistence Summary

- **Persistent Human-in-the-Loop Approval:** High-value refunds (`> INR 2,000`) suspend cleanly via LangGraph `interrupt()` and resume via `Command(resume=...)` backed by `SqliteSaver` checkpoints (`docs/HUMAN_IN_THE_LOOP.md`).
- **Guarded Simulated Refund Persistence:** Eligible automatic (`<= INR 2,000`) and human-approved (`> INR 2,000`) refunds record simulated transactions atomically in SQLite (`docs/DATABASE_DESIGN.md`) while keeping `data/orders.json` unmodified as seed data.
- **Deferred Scope:** Streamlit customer/reviewer UI, traffic analysis (Task 33.3), cost analysis (Task 33.4), governance report (Task 33.5), and final PDF report belong to Phases 6–8.
