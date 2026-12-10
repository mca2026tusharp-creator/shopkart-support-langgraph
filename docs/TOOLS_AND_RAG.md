# Order Tools, Lexical RAG, and Refund Eligibility — Phase 3

## 1. Purpose of Deterministic Tools and RAG

In Phase 2, Gemini was restricted strictly to structured intent classification (`intent`, `confidence`, `order_id`). In Phase 3, we add the three deterministic data and knowledge capabilities that upcoming LangGraph nodes will call explicitly in Phase 4:

1. **Order Lookup & Reference Validation (`tools.py`)**: Grounds order data strictly in `data/orders.json` and prevents hallucinated or conflicting order IDs from being queried.
2. **Explainable Lexical RAG (`retrieval.py`)**: Selects only relevant product or policy documents before calling Gemini, keeping verified retrieval evidence separate from generated prose and validating source citations.
3. **Deterministic Refund Eligibility Engine (`refund_service.py`)**: Enforces Case Study 33's mandatory `INR 2,000` human-approval threshold and prototype refund policies in pure Python using `Decimal` arithmetic—never allowing the LLM to decide or execute refunds.

---

## 2. Order Lookup Workflow (`tools.py`)

- **`normalize_order_id(order_id)`**: Trims whitespace, validates strict `ORD-<digits>` format, and normalizes to uppercase (e.g., `" ord-1001 "` → `"ORD-1001"`).
- **`validate_order_reference(extracted_order_id, messages)`**:
  - Scans **only** `HumanMessage` turns in conversation history (`extract_order_ids_from_messages`).
  - Rejects any order ID returned by Gemini that does not match what the customer actually provided (`status: "ungrounded_order_id"`).
  - Requests clarification whenever the customer mentioned multiple distinct order IDs (`status: "ambiguous_multiple_orders"`) instead of guessing.
- **`lookup_order(order_id)`**:
  - Reads `data/orders.json` in read-only mode (returns fresh copies; never mutates the JSON file).
  - Returns structured results for `found`, `not_found`, `missing_order_id`, and `malformed_order_id`.
  - Omits internal `customer_id` from customer-facing output.
- **`lookup_order_tool`**: Exposed via `@tool("lookup_order")` from `langchain_core.tools` for explicit invocation by Phase 4 graph nodes; it is **not** bound to Gemini for autonomous tool execution.

---

## 3. Document Preparation and Lexical Retrieval Algorithm (`retrieval.py`)

### Document Sources & Metadata
- **`load_product_documents()`** converts each of the 10 items in `data/products.json` into a separate document (`PROD-101` to `PROD-110`) with metadata: `source_file`, `doc_id`, `product_id`, `title`, `category`, and `returnable`.
- **`load_refund_policy_documents()`** converts each of the 7 sections in `data/refund_policy.json` into a separate document (`POL-01` to `POL-07`) with metadata: `source_file`, `doc_id`, `policy_id`, `title`, `category`, and `policy_source` (`original_case_study` vs. `prototype_assumption`).

### Retrieval Algorithm (Pure-Python Lexical TF-IDF)
- Uses **local, explainable lexical TF-IDF cosine similarity** (pure Python standard library—zero paid embedding APIs or external vector databases).
- **Important distinction:** This is lexical TF-IDF retrieval, **not** semantic vector retrieval.
- **Scoring & Ranking Logic:**
  1. Lowercase text, split underscores, remove a small stopword set, and apply transparent suffix normalization while preserving exact IDs (`prod-101`, `pol-07`).
  2. Compute smoothed inverse document frequency $\text{IDF}(t) = \ln\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$.
  3. Include out-of-vocabulary (OOV) query tokens in the query vector norm with maximum IDF weight so unknown product names dilute similarity instead of spuriously matching generic words like `"warranty"`.
  4. Compute cosine similarity in `[0.0, 1.0]`, apply an exact `doc_id` boost (`1.0`) or exact product title boost, sort descending by `(score, doc_id)`, and filter by a minimum relevance threshold (`0.12` for products, `0.08` for refund policies).
  5. When refund policies match a query, `retrieve_refund_policies()` guarantees `POL-07` (mandatory INR 2,000 approval rule) is included in the returned context. Completely irrelevant queries still return `[]`.

---

## 4. RAG Workflow Diagram

```mermaid
flowchart LR
    Q["Customer Query"] --> R["Lexical TF-IDF Retriever (retrieval.py)"]
    P["data/products.json (10 docs)"] --> R
    RP["data/refund_policy.json (7 docs)"] --> R
    R --> CHK{"Relevant Docs Found?"}
    CHK -- "No (empty list)" --> SKIP["Return Clarification (Skip Gemini API Call)"]
    CHK -- "Yes (top-k ranked)" --> GEN["Grounded Gemini Prompt (llm.py)"]
    GEN --> VAL{"Cited Source IDs Valid?"}
    VAL -- "Yes" --> OUT["Return Answer + Separate Source Evidence"]
    VAL -- "No (unverified ID)" --> BLK["Block Answer & Return Safe Fallback"]
```

---

## 5. Grounded Generation & Source Attribution (`generate_grounded_response`)

- **No Wasted API Calls:** If `retrieved_docs` is empty or the query is blank, Gemini is **not** called (`llm_called = False`) and a polite clarification response is returned immediately.
- **Prompt Safeguards:** Treats both customer input and retrieved context as untrusted data, prohibits inventing prices/specs/policies, forbids approving or promising refunds, and requires citing supplied `PROD-XXX` / `POL-XX` IDs.
- **Citation Validation:** `validate_cited_sources()` verifies every `PROD-\d+` or `POL-\d+` reference in the generated answer against the retrieved document IDs. If an unretrieved ID appears, the response is blocked (`grounded = False`, `invalid_citations = [...]`).
- **Separate Evidence Payload:** Returns `answer`, `sources`, `cited_sources`, `invalid_citations`, `retrieved_documents`, `context_passed`, `grounded`, and `llm_called` as separate fields so future UI components can display authentic retrieval evidence.

---

## 6. Deterministic Refund Eligibility & Human Approval Rules (`refund_service.py`)

All monetary comparisons use exact Python `Decimal` values quantized to `0.01`, reading the `INR 2,000` threshold from `config.REFUND_APPROVAL_THRESHOLD_INR` and the `7`-day return window from `data/refund_policy.json`.

| Condition | Policy ID(s) | Source Classification | Outcome |
|---|---|---|---|
| Missing / malformed / conflicting order ID | `POL-01` | Prototype assumption | `eligible = False`, `decision = "needs_clarification"` |
| Unknown order ID | `POL-01` | Prototype assumption | `eligible = False`, `decision = "rejected"` |
| Already refunded (`refund_status="processed"` / `payment_status="refunded"`) | `POL-06` | Prototype assumption | `eligible = False`, `decision = "rejected"` |
| Unpaid order (`payment_status != "paid"`) | `POL-01` | Prototype assumption | `eligible = False`, `decision = "rejected"` |
| Paid order still `processing` or `shipped` | `POL-01`, `POL-02`, `POL-03` | Prototype assumption | `eligible = False`, `decision = "manual_review"` |
| Delivered order past 7-day return window | `POL-02` | Prototype assumption | `eligible = False`, `decision = "rejected"` |
| Non-returnable item (e.g., Personal Care `PROD-108`) without damage/wrong item | `POL-05` | Prototype assumption | `eligible = False`, `decision = "rejected"` |
| Damaged / wrong item within 7 days (unverified) | `POL-01`, `POL-04` (+ `POL-05`), `POL-07` | Prototype + Original | `eligible = False`, `decision = "manual_review"` |
| Eligible delivered or cancelled prepaid order `<= INR 2,000.00` | `POL-01`, `POL-02`/`POL-03`, `POL-07` | Prototype + **Original Case Study 33** | `eligible = True`, `decision = "auto_eligible"`, `requires_approval = False` |
| Eligible delivered or cancelled prepaid order `> INR 2,000.00` | `POL-01`, `POL-02`/`POL-03`, `POL-07` | Prototype + **Original Case Study 33** | `eligible = True`, `decision = "requires_human_approval"`, `requires_approval = True` |

**Verified Boundary Results (`reference_date = "2026-12-10"`):**
- `ORD-1001` (`INR 1,999.00`): `eligible = True`, `decision = "auto_eligible"`, `requires_approval = False`, `refund_executed = False`
- `ORD-1002` (`INR 2,000.00`): `eligible = True`, `decision = "auto_eligible"`, `requires_approval = False`, `refund_executed = False`
- `ORD-1003` (`INR 2,001.00`): `eligible = True`, `decision = "requires_human_approval"`, `requires_approval = True`, `refund_executed = False`
- `ORD-1004` (`INR 3,499.00`): `eligible = True`, `decision = "requires_human_approval"`, `requires_approval = True`, `refund_executed = False`

---

## 7. Actual Live RAG Demonstration Results (`gemini-3.5-flash-lite`)

| # | Scenario | Customer Query | Retrieved Docs & Scores | Context Passed | `llm_called` / `grounded` | Actual Generated Response | Supported? |
|---|---|---|---|---:|---|---|---|
| 1 | Product warranty | `What warranty does the PulseFit Smartwatch S3 come with?` | `PROD-104` (`0.9624`) | 480 chars | `True` / `True` (cited: `PROD-104`) | *"The PulseFit Smartwatch S3 (PROD-104) comes with a 1-year manufacturer warranty."* | Yes |
| 2 | Product specs & availability | `Is the NordicBlend Insulated Steel Bottle 1L in stock and how long does it keep drinks hot?` | `PROD-109` (`1.0`) | 499 chars | `True` / `True` (cited: `PROD-109`) | *"Based on ShopKart records: Availability: The NordicBlend Insulated Steel Bottle 1L is currently out of stock [PROD-109]. Hot retention: It keeps beverages hot for 12 hours [PROD-109]."* | Yes |
| 3 | Refund policy | `What is ShopKart return window and when does a refund require human approval?` | `POL-02` (`0.4871`), `POL-07` (`0.4733`), `POL-06` (`0.0963`) | 1,237 chars | `True` / `True` (cited: `POL-02`, `POL-07`) | Accurately explains 7-calendar-day return window (`[POL-02]`) and INR 2,000 automatic limit vs. explicit human approval above INR 2,000 (`[POL-07]`). | Yes |
| 4 | Unknown product | `Does ShopKart sell the AeroWash Ultrasonic Washing Machine and what is its warranty?` | `[]` | 0 chars | `False` / `False` (0 API calls) | *"I could not find verified ShopKart product or refund policy information matching your question. Please share a valid product name, product ID (such as PROD-101), or clarify your policy question."* | Yes (no hallucination; Gemini skipped) |

---

## 8. Limitations and Prototype Assumptions

- **Fictional Data & No Real Authentication:** All 14 orders, 10 products, and non-threshold policy clauses are fictional; real customer identity/session verification is not implemented in this academic prototype.
- **Full-Order Refunds Only:** Verified refund amounts always equal `order["order_amount"]`; partial refunds are not supported.
- **Lexical Retrieval Trade-Offs:** Local TF-IDF is fast, zero-dependency, and explainable, but relies on lexical overlap rather than synonym-heavy semantic matching.
- **No Refund Execution Yet:** `refund_service.py` evaluates eligibility only (`refund_executed = False`); actual refund execution and human-in-the-loop approval resume belong to later phases.
