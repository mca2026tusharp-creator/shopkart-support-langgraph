# State Definition — Task 33.1 (`SupportState`)

## 1. Purpose of State Management

ShopKart's legacy single-prompt chatbot mixes intent detection, order lookup, policy evaluation, and refund actions inside one unstructured prompt. As a result, it can trigger incorrect refunds and cannot be inspected or unit-tested step by step.

Using an explicit `TypedDict` state (`SupportState` in `state.py`) solves these problems by:

- **Separating data from prompts**: Critical routing fields (`intent`, `confidence`, `refund_amount`, `approval_status`, `escalate`) are stored as typed Python fields instead of being buried in free-form text.
- **Enabling deterministic conditional routing**: Graph edges can enforce hard business rules—such as escalating when `confidence < 0.7`, always escalating `complaint` intents, and requiring human approval when `refund_amount > 2000`.
- **Supporting step-by-step testing**: Individual nodes can be tested in isolation by passing a known `SupportState` dictionary and asserting the returned updates.
- **Preserving conversation history safely**: Attaching LangGraph's `add_messages` reducer to `messages` allows future nodes to append replies without overwriting previous customer turns.

---

## 2. Implemented vs. Planned Functionality

| Scope | Status | Details |
|---|---|---|
| `SupportState` schema (`state.py`) | **Implemented (Phases 1, 4 & 5)** | Preserves all 8 mandatory fields as required keys (`__required_keys__`) and adds minimal checkpoint-serializable `NotRequired` workflow fields (Phase 4 inter-node fields + Phase 5 `thread_id`, `refund_request_id`, `approval_id`, `refund_transaction_id`, `refund_executed`). |
| `create_initial_state()` helper (`state.py`) | **Implemented (Phase 1)** | Creates clean, independent initial state dictionaries containing the 8 mandatory fields without fabricating classification or approval values. |
| `classify_intent` node function & routing helpers (`classifier.py`, `llm.py`) | **Implemented (Phase 2)** | Gemini structured output classification, deterministic `< 0.7` / `complaint` escalation flag updates, safe failure handling, and accurate `retries` tracking. |
| Order tools, lexical RAG, and deterministic refund eligibility (`tools.py`, `retrieval.py`, `refund_service.py`) | **Implemented (Phases 3 & 5)** | SQLite-authoritative order lookup (with JSON fallback for standalone tests), customer-context order-reference validation, TF-IDF retrieval, grounded generation, and exact `Decimal` refund eligibility evaluation. |
| Compiled LangGraph `StateGraph`, HITL `interrupt()`/`Command(resume)`, SQLite persistence & approval service (`graph.py`, `nodes.py`, `routing.py`, `database.py`, `approval_service.py`) | **Implemented (Phases 4 & 5)** | Complete 9-node graph with persistent `SqliteSaver` checkpoints, genuine human approval interruption/resumption, atomic simulated refund execution, and audit logging. |
| Streamlit UI, traffic/cost analytics & final governance report | **Planned (Phases 6–8)** | No UI dashboards or Tasks 33.3–33.5 analytics exist yet. |

---

## 3. Mandatory `SupportState` Fields

| Field | Data Type | Initial Value | Purpose | Planned Writing Node(s) |
|---|---|---|---|---|
| `messages` | `Annotated[list[AnyMessage], add_messages]` | `[HumanMessage(content=...)]` (or `[]` if no query provided) | Stores structured conversation history using LangGraph's append reducer. | Initialized by `create_initial_state()`; appended by `order_status`, `refund_policy`, `process_refund`, `escalate_human`, `respond`, and planned `product_rag` node. |
| `intent` | `Optional[IntentType]` (`Literal[...] \| None`) | `None` | Stores the classified customer support intent. | `classify_intent` |
| `confidence` | `float` | `0.0` | Stores the classifier's confidence score (0.0 to 1.0) used against the `0.7` threshold. | `classify_intent` |
| `order_id` | `Optional[str]` | `None` | Stores the extracted and verified ShopKart order identifier (e.g., `ORD-1001`). | `classify_intent` (initial extraction), `order_status` (verification) |
| `refund_amount` | `float` | `0.0` | Stores the verified refund amount in INR checked against the `INR 2,000` threshold. | `refund_policy` |
| `approval_status` | `ApprovalStatus` (`Literal[...]`) | `"not_required"` | Tracks human approval status for refunds above INR 2,000. | `human_approval` (and updated to `"pending"` when routed for approval) |
| `retries` | `int` | `0` | Counts recoverable node/tool failures or clarification retries to prevent infinite loops. | `classify_intent` (implemented in Phase 2 for bounded transient API retries) and planned failure-handling nodes |
| `escalate` | `bool` | `False` | Flags whether the conversation must be handed off to a human support agent. | `classify_intent` (implemented in Phase 2 when `confidence < 0.7`, `intent == "complaint"`, or classification fails) and planned `escalate_human` node |

---

## 3B. Optional Phase 4 Workflow Fields (`NotRequired`)

Added in Phase 4 to pass verified data, retrieved sources, and actual execution traces between graph nodes while keeping `create_initial_state()` and all 8 mandatory fields untouched:

| Field | Data Type | Purpose | Writing Node(s) |
|---|---|---|---|
| `verified_order` | `NotRequired[Optional[dict[str, Any]]]` | Sanitized order record from `tools.lookup_order` (omits internal `customer_id`). | `classify_intent` (reset), `order_status`, `refund_policy` |
| `retrieved_documents` | `NotRequired[list[dict[str, Any]]]` | Ranked TF-IDF product or policy documents with relevance scores and metadata. | `classify_intent` (reset), `refund_policy`, `product_rag` |
| `source_ids` | `NotRequired[list[str]]` | Verified source identifiers (`PROD-XXX`, `POL-XX`) kept separate from generated prose. | `classify_intent` (reset), `refund_policy`, `product_rag` |
| `refund_eligibility` | `NotRequired[Optional[dict[str, Any]]]` | Deterministic evaluation result from `refund_service.evaluate_refund_eligibility`. | `classify_intent` (reset), `refund_policy` |
| `response_text` | `NotRequired[str]` | Customer-facing draft prepared by specialist nodes and finalized by `respond`. | All specialist nodes & `respond` |
| `handoff_summary` | `NotRequired[Optional[str]]` | Structured human escalation summary (no secrets or `customer_id`). | `classify_intent` (reset), `escalate_human` |
| `workflow_status` | `NotRequired[str]` | Explicit machine-readable outcome label (`pending_human_approval`, `refund_processed_simulated`, `refund_rejected`, `refund_already_processed`, `refund_processing_failed`, `escalated_to_human`, etc.). | All 9 graph nodes |
| `execution_trace` | `NotRequired[Annotated[list[dict[str, Any]], append_trace]]` | Accumulated record of actual executed nodes using the non-mutating `append_trace` reducer. | All 9 graph nodes |
| `thread_id` | `NotRequired[Optional[str]]` | Unique LangGraph workflow thread ID tying checkpoints to SQLite `refund_requests` and `audit_logs`. | `run_support_graph` (at graph entry) |
| `refund_request_id` | `NotRequired[Optional[str]]` | Persistent SQLite `refund_requests.request_id` created idempotently for eligible refunds. | `classify_intent` (reset), `refund_policy`, `human_approval`, `process_refund` |
| `approval_id` | `NotRequired[Optional[str]]` | Verified SQLite `approvals.approval_id` linked to the human reviewer's decision. | `classify_intent` (reset), `human_approval`, `process_refund` |
| `refund_transaction_id` | `NotRequired[Optional[str]]` | Simulated refund transaction identifier (`SIM-REF-...`) recorded in SQLite `refunds`. | `classify_intent` (reset), `process_refund` |
| `refund_executed` | `NotRequired[bool]` | `True` only after an atomic SQLite simulated refund transaction commits cleanly. | `classify_intent` (reset), `human_approval`, `process_refund` |

> All fields are JSON/msgpack checkpoint-serializable. No SQLite connections or API credentials are stored in `SupportState`.

---

## 4. Controlled Field Values

### Supported Intent Values (`SUPPORTED_INTENTS`)

- `order_status` — Checking delivery, shipment, or processing status of an order.
- `refund` — Requesting a refund or return eligibility check.
- `product_question` — Asking about product features, warranty, availability, or specifications (handled by the planned Product RAG node).
- `complaint` — Expressing dissatisfaction or filing a service/product complaint (always escalated to a human).
- `other` — General or out-of-scope queries receiving a help menu.

### Approval Status Values (`APPROVAL_STATUSES`)

- `not_required` — Default initial state, or eligible refund at or below INR 2,000.
- `pending` — Eligible refund above INR 2,000 waiting for human review.
- `approved` — Human reviewer approved the refund for execution.
- `rejected` — Human reviewer declined the refund request.

---

## 5. Node Ownership Summary (Implemented in Phases 2–4)

All 9 graph nodes are implemented in `nodes.py` and wired into `graph.py`:

- `classify_intent`: Writes `intent`, `confidence`, extracted `order_id`, `escalate`, optional `retries` (on transient retry), and resets per-request financial/working fields (`refund_amount=0.0`, `approval_status="not_required"`, `verified_order=None`, etc.).
- `order_status`: Writes verified `order_id`, `verified_order`, `response_text`, `workflow_status`, and `execution_trace`.
- `refund_policy`: Writes verified `order_id`, `verified_order`, `refund_amount`, `refund_eligibility`, `retrieved_documents`, `source_ids`, `response_text`, `workflow_status`, and `execution_trace`.
- `product_rag`: Writes `retrieved_documents`, `source_ids`, `response_text`, `workflow_status`, and `execution_trace`.
- `other_help_menu`: Writes static `response_text`, `workflow_status`, and `execution_trace`.
- `process_refund`: Re-verifies SQLite order, payment, eligibility, exact paise amount, and (for `> INR 2,000`) unconsumed persistent approval before recording an atomic simulated refund transaction (`refund_executed=True`, `refund_transaction_id`).
- `human_approval`: Idempotently creates a pending `refund_requests` row, suspends via LangGraph `interrupt()`, and upon `Command(resume=...)` validates the reviewer decision against SQLite before writing `approval_status`, `approval_id`, and `workflow_status`.
- `escalate_human`: Sets `escalate = True` and writes `handoff_summary`, `response_text`, `workflow_status`, and `execution_trace`.
- `respond`: Appends one final `AIMessage` to `messages` and updates `response_text`, `workflow_status`, and `execution_trace`.
