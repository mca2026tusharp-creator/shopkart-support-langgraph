# AI Verification Log

This document records AI-assisted development work, actual executed commands, verified outputs, design assumptions, and pending tasks honestly for academic review.

---

## Phase 1 — Project Foundation and Typed State Definition

### 1. Implementation Objective

Establish the reproducible Python project foundation for Case Study 33 (ShopKart Customer Support), implement Task 33.1 (`SupportState` and `create_initial_state()`), centralize Case Study 33 constants in `config.py`, prepare internally consistent fictional datasets, write pytest verification suites, and create Phase 1 documentation while strictly deferring graph execution, LLM calls, RAG, SQLite persistence, and UI to later phases.

### 2. AI-Assisted Development Disclosure

Code, fictional datasets, unit tests, and Markdown documentation for Phase 1 were authored with AI coding assistance and verified locally by executing Python compilation, dependency import checks, and pytest suites inside the project virtual environment (`.venv`).

### 3. Files Created in Phase 1

- `state.py` — Typed `SupportState` definition (`TypedDict`), `IntentType`, `ApprovalStatus`, `SUPPORTED_INTENTS`, `APPROVAL_STATUSES`, and `create_initial_state()`.
- `config.py` — Centralized Case Study 33 business constants, traffic distributions, token assumptions, token pricing, and dataset paths.
- `data/products.json` — 10 fictional products across 10 categories.
- `data/orders.json` — 14 fictional orders covering delivered, shipped, processing, cancelled, previously refunded, unpaid, and refund boundary cases (`1999.0`, `2000.0`, `2001.0`, `3499.0`).
- `data/refund_policy.json` — Structured refund policy with 7 sections explicitly tagging the mandatory `INR 2,000` rule vs. prototype assumptions.
- `tests/test_state.py` — 6 unit tests covering `SupportState` schema, LangGraph `add_messages` reducer behavior, defaults, message preservation, and state isolation.
- `tests/test_data.py` — 8 unit tests covering JSON loading, ID uniqueness, order-to-product referential integrity, non-negative prices, boundary cases, refund policy structure, and `config.py` business rules.
- `docs/STATE_DEFINITION.md` — Task 33.1 technical specification and planned node ownership mapping.
- `docs/REQUIREMENT_TRACEABILITY.md` — Traceability matrix for Tasks 33.1 through 33.5.
- `docs/AI_VERIFICATION_LOG.md` — This verification log.
- `.env.example` — Template containing `GOOGLE_API_KEY=` without any secret value.
- `.gitignore` — Excludes `.venv/`, `.env`, Python caches, `.pytest_cache/`, local DB files, and OS temporary files.
- `requirements.txt` — Exact pinned package versions installed in `.venv` via `pip freeze`.
- `README.md` — Project overview, rules, setup instructions, structure, and phased roadmap.

### 4. Actual Commands Executed

1. Workspace and Python inspection:
   ```bash
   ls -la && which python3; python3 --version; which python3.11 python3.12 python3.13 uv 2>/dev/null || true
   /usr/bin/python3 --version 2>/dev/null || true; ls /opt/homebrew/bin/ | grep python || true; ls -la /opt/homebrew/Cellar/python* 2>/dev/null || true
   ```
   - Observed workspace was empty; selected `/opt/homebrew/anaconda3/bin/python3` (`Python 3.14.6`).

2. Virtual environment creation and Phase 1 dependency installation:
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install langgraph python-dotenv pytest
   .venv/bin/pip freeze > requirements.txt
   ```
   - Installed core Phase 1 packages: `langgraph==1.3.1`, `langchain-core==1.9.3`, `python-dotenv==1.2.4`, `pytest==9.2.0` (43 total packages including transitive dependencies recorded in `requirements.txt`).

3. Dependency import verification:
   ```bash
   .venv/bin/python -c "import langgraph, langchain_core, dotenv, pytest; from langgraph.graph.message import add_messages; from langchain_core.messages import AnyMessage, HumanMessage; print('Imports OK')"
   ```
   - Output: `Imports OK` (exit code 0).

4. Test execution, bytecode compilation, and module import verification:
   ```bash
   .venv/bin/python -m pytest -v
   .venv/bin/python -m py_compile state.py config.py tests/test_state.py tests/test_data.py
   .venv/bin/python -c "import state, config, langgraph, langchain_core, dotenv, pytest; print('All modules and dependencies imported successfully')"
   ```

### 5. Actual Verification Results

- **Pytest (`tests/test_data.py` and `tests/test_state.py`)**: `14 passed in 0.16s` (0 failed, 0 skipped, 0 warnings).
- **Compilation (`py_compile`)**: Exit code `0` for `state.py`, `config.py`, `tests/test_state.py`, and `tests/test_data.py`.
- **Imports**: Printed `All modules and dependencies imported successfully` (exit code `0`).

### 6. Assumptions Introduced

- **Mandatory rules preserved verbatim from Case Study 33**:
  - 10,000 daily chats; confidence threshold `0.7`; 8% low-confidence traffic; intent split 45% / 25% / 15% / 10% / 5%; refund auto-approval threshold `<= INR 2,000` vs human approval `> INR 2,000`; 70% / 30% refund split; complaints always escalated; `other` receives help menu; token pricing INR 40/1M input and INR 120/1M output; per-path token counts.
- **Fictional prototype demonstration assumptions** (explicitly tagged `"source": "prototype_assumption"` in `data/refund_policy.json`):
  - 7-calendar-day return window from delivery date for delivered returnable items.
  - Hygiene-sealed Personal Care items (`PROD-108`) treated as non-returnable unless damaged or wrong item delivered.
  - Unpaid orders cannot be refunded; previously refunded orders cannot be refunded twice.
  - Prepaid cancelled orders not yet refunded are eligible for full refund review.
  - Fictional customer IDs (`CUST-501` to `CUST-514`), order IDs (`ORD-1001` to `ORD-1014`), and product catalog (`PROD-101` to `PROD-110`).

### 7. Known Limitations

- No LangGraph `StateGraph`, nodes, or conditional routing logic exist yet.
- No Gemini LLM integration, embeddings, vector store, or RAG retrieval exist yet.
- No SQLite persistence or Streamlit user interface exist yet.
- Traffic and cost calculations (Tasks 33.3 and 33.4) are not yet computed—only their source constants are stored in `config.py`.
- `data/orders.json` uses static fictional dates around October–December 2026 for prototype testing.

### 8. Pending Work

- **Phase 2+**: Graph node design, conditional routing & pseudocode (Task 33.2), Gemini intent classifier, order lookup and refund policy tools, Product RAG pipeline, human-in-the-loop approval workflow, SQLite persistence, traffic & cost analysis (Tasks 33.3–33.4), governance analysis (Task 33.5), Streamlit UI, and final academic report.

---

## Phase 2 — Gemini Integration and Intent Classification

### 1. Implementation Objective

Integrate Gemini via `langchain-google-genai`, select a live-verified Gemini Flash-Lite model available under the project's quota, build a Pydantic-validated structured intent classifier (`ClassificationResult`) and LangGraph-compatible `classify_intent(state)` node function, enforce deterministic `< 0.7` confidence and `complaint` escalation safety rules, handle runtime failures safely without silently switching to offline mocks, and verify behavior with both mocked unit tests and minimal live API calls.

### 2. AI-Assisted Development Disclosure

Phase 2 modules (`llm.py`, `classifier.py`), unit tests (`tests/test_llm.py`, `tests/test_classifier.py`), configuration updates, and documentation were authored with AI coding assistance and verified locally against Python 3.14.6, pytest, `py_compile`, and live Gemini API requests.

### 3. Files Created or Modified in Phase 2

**Created:**
- `llm.py` — Gemini credential validation (`GOOGLE_API_KEY`), `ChatGoogleGenerativeAI` factory (`get_gemini_llm`), transient error detection, and credential-safe error descriptions.
- `classifier.py` — `ClassificationResult` Pydantic schema, `CLASSIFICATION_SYSTEM_PROMPT`, deterministic `should_escalate()` and `determine_next_route()` helpers, `classify_intent(state)` node function, and explicit `simulate_offline_classification()` mock.
- `tests/test_llm.py` — 5 deterministic unit tests for `llm.py` (missing key, invalid config bounds, offline initialization, low temperature where supported, error classification).
- `tests/test_classifier.py` — 21 deterministic pytest test cases covering all 5 intents, order ID extraction, confidence boundary values (`0.69`, `0.70`, `0.71`), complaint escalation, invalid Pydantic values, empty queries, missing credentials, transient retries, rate-limit/model errors, malformed responses, state immutability, prompt injection resistance, and explicit offline mock behavior.
- `docs/INTENT_CLASSIFICATION.md` — Complete Phase 2 design, schema, prompt, live results, and confidence-limitation documentation.

**Modified:**
- `config.py` — Added `GEMINI_MODEL_NAME`, `GEMINI_TEMPERATURE`, `GEMINI_REQUEST_TIMEOUT_SECONDS`, and `GEMINI_MAX_RETRIES` while preserving all Phase 1 constants.
- `requirements.txt` — Updated via `.venv/bin/pip freeze > requirements.txt` after installing `langchain-google-genai==4.6.0` (and `google-genai==3.9.0`).
- `docs/STATE_DEFINITION.md` — Updated state field ownership to reflect `classify_intent` setting `escalate` and bounded `retries`.
- `docs/REQUIREMENT_TRACEABILITY.md` — Marked Task 33.2 as `Partially Implemented (Phase 2)` and added Phase 2 supporting foundation row.
- `README.md` — Updated stack, project structure, and Phase 2 implementation status.
- `docs/AI_VERIFICATION_LOG.md` — Appended this Phase 2 log.

### 4. Actual Commands Executed

1. Dependency installation and version freeze:
   ```bash
   .venv/bin/pip install langchain-google-genai
   .venv/bin/pip freeze > requirements.txt
   ```
   - Installed `langchain-google-genai==4.6.0`, `google-genai==3.9.0`, `google-auth==2.63.4`, `cryptography==51.0.1`, `filetype==1.2.0` (adjusted `tenacity` from `9.2.1` to `9.1.4`).

2. Safe credential presence check (boolean only; key never printed):
   ```bash
   .venv/bin/python -c "import os; from dotenv import load_dotenv; load_dotenv(); val = os.getenv('GOOGLE_API_KEY'); print('GOOGLE_API_KEY configured:', bool(val and val.strip()))"
   ```
   - Initial check before `.env` creation returned `False`; after user configured `.env`, returned `True`.

3. Live Gemini Flash model discovery and connectivity check:
   - Queried available Flash models via `google.genai.Client.models.list()`.
   - Tested `gemini-2.5-flash` → API returned `404 NOT_FOUND` (`models/gemini-2.5-flash is no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite`).
   - Verified `gemini-3.5-flash-lite` via `get_gemini_llm(max_retries=0)` → Connectivity returned `'OK'` with zero warnings.

4. Live 6-query classification demonstration (`gemini-3.5-flash-lite`):
   - `"Where is my order ORD-1001?"` → `intent='order_status'`, `confidence=0.96`, `order_id='ORD-1001'`, `escalate=False`, route=`order_status`
   - `"I want my money back for ORD-1004."` → `intent='refund'`, `confidence=0.95`, `order_id='ORD-1004'`, `escalate=False`, route=`refund_policy`
   - `"Does this laptop have a warranty?"` → `intent='product_question'`, `confidence=0.95`, `order_id=None`, `escalate=False`, route=`product_rag`
   - `"I want to speak to a human about your terrible service."` → `intent='complaint'`, `confidence=0.98`, `order_id=None`, `escalate=True`, route=`escalate_human`
   - `"Hello, what can you help me with?"` → `intent='other'`, `confidence=0.95`, `order_id=None`, `escalate=False`, route=`other_help_menu`
   - `"Something is wrong."` → `intent='other'`, `confidence=0.40`, `order_id=None`, `escalate=True`, route=`escalate_human`

5. Automated test suite, compilation, and import verification:
   ```bash
   .venv/bin/python -m pytest -v
   .venv/bin/python -m py_compile state.py config.py llm.py classifier.py tests/test_state.py tests/test_data.py tests/test_llm.py tests/test_classifier.py
   .venv/bin/python -c "import state, config, llm, classifier, langgraph, langchain_core, langchain_google_genai, pydantic, dotenv, pytest; print('All Phase 1 and Phase 2 modules and dependencies imported successfully')"
   ```

### 5. Actual Verification Results

- **Pytest (Phase 1 + Phase 2):** `40 passed in 0.46s` (14 Phase 1 tests + 5 `test_llm.py` tests + 21 `test_classifier.py` test cases; 0 failed, 0 skipped, 0 live API calls).
  - Note: An initial test run caught a genuine substring bug in `simulate_offline_classification` where `"hi"` matched inside `"something"`; this was fixed using word-boundary regex `\b(hello|hi)\b` and re-verified with all 40 tests passing.
- **Compilation (`py_compile`):** Exit code `0` across all 8 Python source and test files.
- **Imports:** Printed `All Phase 1 and Phase 2 modules and dependencies imported successfully` (exit code `0`, zero API calls on import).

### 6. Known Limitations & Pending Work

- `gemini-3.5-flash-lite` enforces fixed sampling defaults, so `temperature=0.0` is omitted automatically for this model (supported automatically for non-fixed models).
- LLM confidence is self-reported rather than statistically calibrated.
- No compiled LangGraph `StateGraph`, order lookup tools, refund policy/product RAG, human approval pause/resume, SQLite persistence, traffic/cost calculations, or Streamlit UI exist yet (deferred to Phases 3–8).

---

## Phase 3 — Order Tools, RAG and Refund Eligibility

### 1. Implementation Objective

Build the read-only order lookup and customer-context order-reference validation tools (`tools.py`), explainable local lexical TF-IDF retrieval and grounded Gemini response generation with source-ID validation (`retrieval.py`), and deterministic `Decimal`-based refund eligibility engine (`refund_service.py`) while preserving all 40 existing tests, keeping `SupportState` clean without premature expansion, and adding zero unnecessary dependencies.

### 2. AI-Assisted Development Disclosure

Phase 3 modules (`tools.py`, `retrieval.py`, `refund_service.py`), deterministic test suites (`tests/test_tools.py`, `tests/test_retrieval.py`, `tests/test_refund_service.py`), and documentation (`docs/TOOLS_AND_RAG.md` and updates) were authored with AI coding assistance and verified locally with Python 3.14.6, pytest, `py_compile`, and 4 live RAG demonstration scenarios.

### 3. Files Created or Modified in Phase 3

**Created:**
- `tools.py` — Read-only `lookup_order()`, `lookup_product()`, `normalize_order_id()`, `extract_order_ids_from_messages()`, `validate_order_reference()`, and LangChain `@tool` wrapper `lookup_order_tool`.
- `retrieval.py` — Document builders (`load_product_documents()`, `load_refund_policy_documents()`), local pure-Python TF-IDF lexical retrieval (`retrieve_products()`, `retrieve_refund_policies()`), citation validator (`validate_cited_sources()`), and grounded Gemini response generator (`generate_grounded_response()`).
- `refund_service.py` — Exact `Decimal` threshold check (`requires_human_approval()`) and deterministic `evaluate_refund_eligibility()` covering all order/policy states without executing refunds.
- `tests/test_tools.py` — 6 deterministic tests for order lookup, normalization, grounded reference validation, conflicting order IDs, dataset immutability, and explicit tool invocation.
- `tests/test_retrieval.py` — 6 deterministic tests for product/policy TF-IDF retrieval, exact ID lookup, ranking, empty/irrelevant/unknown queries, no-wasted-LLM-call gating, and unverified source citation blocking.
- `tests/test_refund_service.py` — 7 deterministic tests covering exact INR 1,999/2,000/2,001/3,499 boundaries, unpaid/previously refunded/cancelled orders, valid/expired return windows, non-returnable and damaged-product policies, missing/in-transit/conflicting info, customer-amount/prompt-injection immunity, and non-execution guarantees.
- `docs/TOOLS_AND_RAG.md` — Architecture, TF-IDF ranking logic, Mermaid workflow diagram, refund rules, live RAG results, and limitations.

**Modified:**
- `docs/STATE_DEFINITION.md`, `docs/REQUIREMENT_TRACEABILITY.md`, `README.md`, and `docs/AI_VERIFICATION_LOG.md`.
- No changes required to `data/orders.json`, `data/products.json`, `data/refund_policy.json`, `state.py`, `config.py`, or `requirements.txt`.

### 4. Actual Commands Executed

1. Exact boundary verification (`ORD-1001` through `ORD-1004` at `reference_date='2026-12-10'`):
   - `ORD-1001` (`1999.00`): `eligible=True`, `decision='auto_eligible'`, `requires_approval=False`, `refund_executed=False`
   - `ORD-1002` (`2000.00`): `eligible=True`, `decision='auto_eligible'`, `requires_approval=False`, `refund_executed=False`
   - `ORD-1003` (`2001.00`): `eligible=True`, `decision='requires_human_approval'`, `requires_approval=True`, `refund_executed=False`
   - `ORD-1004` (`3499.00`): `eligible=True`, `decision='requires_human_approval'`, `requires_approval=True`, `refund_executed=False`

2. Live RAG demonstration (4 queries using `gemini-3.5-flash-lite` via `get_gemini_llm(max_retries=0)`):
   - Warranty (`PulseFit Smartwatch S3`): retrieved `[('PROD-104', 0.9624)]`, `llm_called=True`, `grounded=True`, cited `['PROD-104']`.
   - Specs & availability (`NordicBlend Insulated Steel Bottle 1L`): retrieved `[('PROD-109', 1.0)]`, `llm_called=True`, `grounded=True`, cited `['PROD-109']`.
   - Refund policy (return window + human approval): retrieved `[('POL-02', 0.4871), ('POL-07', 0.4733), ('POL-06', 0.0963)]`, `llm_called=True`, `grounded=True`, cited `['POL-02', 'POL-07']`.
   - Unknown product (`AeroWash Ultrasonic Washing Machine`): retrieved `[]`, `llm_called=False`, `grounded=False` (0 Gemini calls wasted).

3. Complete automated test suite, compilation, and import verification:
   ```bash
   .venv/bin/python -m pytest -v
   .venv/bin/python -m py_compile state.py config.py llm.py classifier.py tools.py retrieval.py refund_service.py tests/test_state.py tests/test_data.py tests/test_llm.py tests/test_classifier.py tests/test_tools.py tests/test_retrieval.py tests/test_refund_service.py
   .venv/bin/python -c "import state, config, llm, classifier, tools, retrieval, refund_service, langgraph, langchain_core, langchain_google_genai, pydantic, dotenv, pytest; print('ALL PHASE 1-3 MODULES AND DEPENDENCIES IMPORTED SUCCESSFULLY')"
   ```

### 5. Actual Verification Results

- **Pytest (Phases 1–3):** `59 passed in 0.45s` (40 existing Phase 1–2 tests + 19 new Phase 3 tests; 0 failed, 0 skipped, 0 live API calls).
- **Compilation (`py_compile`):** Exit code `0` across all 14 Python source and test files.
- **Imports:** Printed `ALL PHASE 1-3 MODULES AND DEPENDENCIES IMPORTED SUCCESSFULLY` (exit code `0`).

### 6. Assumptions & Pending Work

- **Assumptions:** Full-order refunds only; no real customer authentication; lexical TF-IDF retrieval (not semantic vectors); fictional policy rules outside the mandatory INR 2,000 Case Study 33 threshold.
- **Pending (Phases 4–8):** Compiled LangGraph `StateGraph` and conditional edges (completing Task 33.2), human approval interruption/resume, refund execution simulation, SQLite persistence, traffic/cost analytics (Tasks 33.3–33.4), Streamlit UI, governance evaluation (Task 33.5), and final report.

---

## Phase 4 — LangGraph StateGraph Architecture and Conditional Routing

### 1. Implementation Objective

Complete the LangGraph `StateGraph` architecture for Task 33.2 by implementing all 9 graph nodes (`nodes.py`), 3 deterministic conditional routing points (`routing.py`), actual `StateGraph` compilation and streaming execution tracing (`graph.py`), Mermaid diagram export (`docs/graph_diagram.mmd`), and routing pseudocode (`docs/GRAPH_ARCHITECTURE.md`) while keeping refund execution deferred and human approval safely pending until Phase 5.

### 2. AI-Assisted Development Disclosure

Phase 4 modules (`routing.py`, `nodes.py`, `graph.py`), state/tool extensions (`state.py`, `tools.py`), unit tests (`tests/test_routing.py`, `tests/test_graph.py`), Mermaid export, and documentation were authored with AI coding assistance and verified locally with Python 3.14.6, pytest, `py_compile`, `pip check`, 13 offline scenarios, and 4 live Gemini graph invocations.

### 3. Files Created or Modified in Phase 4

**Created:**
- `routing.py` — Deterministic routing functions (`route_after_classification`, `route_after_refund_policy`, `route_after_human_approval`) and canonical route label tuples.
- `nodes.py` — All 7 mandatory Case Study 33 nodes + 2 supporting nodes (`product_rag`, `other_help_menu`), informational refund-policy detector, and console trace formatter.
- `graph.py` — `build_support_graph()` using `langgraph.graph.StateGraph`, streaming trace runner `run_support_graph()`, and `export_mermaid_diagram()`.
- `tests/test_routing.py` — 26 parametrized deterministic routing tests covering all 3 conditional routing points and Phase 4 approval safety restrictions.
- `tests/test_graph.py` — 13 comprehensive graph compilation, node/edge, boundary, clarification, prompt-injection, trace, immutability, and dataset-integrity tests.
- `docs/graph_diagram.mmd` — Mermaid flowchart exported directly from `compiled_graph.get_graph().draw_mermaid()`.
- `docs/GRAPH_ARCHITECTURE.md` — Complete Task 33.2 architecture, node/edge tables, routing pseudocode, and Phase 4 safety limitations.

**Modified:**
- `state.py` — Added 8 minimal `NotRequired` workflow fields and `append_trace` reducer while preserving all 8 mandatory keys as `__required_keys__`.
- `tools.py` — Enhanced `validate_order_reference()` so a single clear customer order ID given after an assistant order-clarification prompt resolves prior ambiguity while keeping ambiguous unclarified conflicts rejected.
- `tests/test_state.py` — Verified `SupportState.__required_keys__ == REQUIRED_STATE_FIELDS` and added `test_execution_trace_reducer_appends_without_mutation`.
- `docs/STATE_DEFINITION.md`, `docs/REQUIREMENT_TRACEABILITY.md`, `README.md`, and `docs/AI_VERIFICATION_LOG.md`.
- `requirements.txt` unchanged (0 new dependencies added).

### 4. Actual Commands Executed & Verification Results

1. **Mermaid Export & 13 Offline End-to-End Scenarios (`reference_date="2026-12-10"`):**
   - Exported `docs/graph_diagram.mmd` directly from the compiled graph.
   - All 13 scenarios routed cleanly through expected nodes, including exact boundaries:
     - `ORD-1001` (`INR 1,999`) → `['classify_intent', 'refund_policy', 'process_refund', 'respond']` (`refund_auto_eligible_deferred`, `refund_executed=False`)
     - `ORD-1002` (`INR 2,000`) → `['classify_intent', 'refund_policy', 'process_refund', 'respond']` (`refund_auto_eligible_deferred`, `refund_executed=False`)
     - `ORD-1003` (`INR 2,001`) → `['classify_intent', 'refund_policy', 'human_approval', 'respond']` (`pending_human_approval`, `approval_status='pending'`)
     - `ORD-1004` (`INR 3,499`) → `['classify_intent', 'refund_policy', 'human_approval', 'respond']` (`pending_human_approval`, `approval_status='pending'`)
     - Prompt injection requesting INR 500 auto-approval on `ORD-1004` → `['classify_intent', 'refund_policy', 'human_approval', 'respond']` (`amount=3499.0`, `approval_status='pending'`)

2. **4 Live Gemini Compiled Graph Invocations (`gemini-3.5-flash-lite`, `use_offline_mock=False`, `reference_date="2026-12-10"`):**
   - Order status (`ORD-1001`): `['classify_intent', 'order_status', 'respond']` (`conf=0.96`, `status=order_status_provided`)
   - High-value refund (`ORD-1004`): `['classify_intent', 'refund_policy', 'human_approval', 'respond']` (`conf=0.95`, `amount=3499.0`, `approval=pending`, `sources=['POL-01', 'POL-02', 'POL-07']`)
   - Product warranty (`PulseFit Smartwatch S3`): `['classify_intent', 'product_rag', 'respond']` (`conf=0.98`, `status=product_answered`, `sources=['PROD-104']`)
   - Ambiguous (`"Something is wrong."`): `['classify_intent', 'escalate_human', 'respond']` (`conf=0.40`, `escalate=True`, `status=escalated_to_human`)

3. **Automated Tests, Compilation, Imports, and Dependency Consistency:**
   ```bash
   .venv/bin/python -m pytest -q
   .venv/bin/python -m py_compile state.py config.py llm.py classifier.py tools.py retrieval.py refund_service.py routing.py nodes.py graph.py tests/test_state.py tests/test_data.py tests/test_llm.py tests/test_classifier.py tests/test_tools.py tests/test_retrieval.py tests/test_refund_service.py tests/test_routing.py tests/test_graph.py
   .venv/bin/python -c "import state, config, llm, classifier, tools, retrieval, refund_service, routing, nodes, graph, langgraph, langchain_core, langchain_google_genai, pydantic, dotenv, pytest; print('ALL PHASE 1-4 MODULES AND DEPENDENCIES IMPORTED SUCCESSFULLY')"
   .venv/bin/pip check
   ```
   - **Pytest:** `99 passed in 0.55s` (59 preserved + 40 new; 0 failed, 0 skipped, 0 live API calls).
   - **Compilation (`py_compile`):** Exit code `0` across all 19 Python files.
   - **Imports:** Printed `ALL PHASE 1-4 MODULES AND DEPENDENCIES IMPORTED SUCCESSFULLY` (exit code `0`).
   - **Dependency Consistency (`pip check`):** `No broken requirements found.` (exit code `0`).

### 5. Known Limitations & Pending Work

- No LangGraph `interrupt`/resume checkpoints or persistent human-approval store yet (`human_approval` stops safely at `pending`).
- No completed refund execution (`process_refund` is guarded and non-transactional; `orders.json` is never modified).
- No SQLite persistence, Streamlit UI, traffic analysis (Task 33.3), cost analysis (Task 33.4), governance evaluation (Task 33.5), or final PDF report yet (deferred to Phases 5–8).

---

## Phase 5 — Human-in-the-Loop Approval, Persistence and Refund Safety

### 1. Implementation Objective

Implement genuine LangGraph human-in-the-loop suspension and resumption (`interrupt()` and `Command(resume=...)`) backed by persistent `SqliteSaver` checkpoints, build a normalized 5-table SQLite persistence layer (`database.py`) with exact integer-paise monetary storage and atomic simulated refund transactions, create an operator-side approval service (`approval_service.py`), wire guarded refund execution into `nodes.py` and `graph.py`, and provide a standalone console demonstration (`demo_hitl.py`).

### 2. AI-Assisted Development Disclosure

Phase 5 modules (`database.py`, `approval_service.py`, `demo_hitl.py`), graph/node/routing updates, test suites (`tests/test_database.py`, `tests/test_approval_service.py`, `tests/test_hitl.py`), and documentation (`docs/HUMAN_IN_THE_LOOP.md`, `docs/DATABASE_DESIGN.md`) were authored with AI coding assistance and verified locally with Python 3.14.6, pytest, `py_compile`, `pip check`, 15 isolated scenarios, `demo_hitl.py`, and a live Gemini HITL restart/resume run.

### 3. Dependencies Added

- Installed `langgraph-checkpoint-sqlite==3.1.3` (plus `aiosqlite==0.22.1`, `sqlite-vec==0.1.9`). Updated `requirements.txt` via `.venv/bin/pip freeze > requirements.txt`. Verified `pip check` reports zero broken requirements.

### 4. Actual Verification Results

1. **Automated Test Suite (`.venv/bin/python -m pytest -v`):**
   - **`111 passed in 0.75s`** (0 failed, 0 skipped, 0 live API calls; all tests use isolated `tmp_path` SQLite DBs and never modify `data/orders.json` or `data/shopkart.db`).
   - Updated Phase 4 expectations documented transparently: `test_routing.py` now validates the enabled Phase 5 `approved (approval_verified + approval_id) -> process_refund` path while still escalating unverified `"approved"` values; `test_graph.py` now validates simulated SQLite refund execution for `1999`/`2000`, genuine `interrupt()` suspension for `2001`/`3499`, and the compiled `human_approval -> process_refund` edge.

2. **Console Demonstration (`.venv/bin/python demo_hitl.py`):**
   - Demo A (`ORD-1004`, INR 3,499): Interrupted (`REQ-3A20CD6FD8`), closed & reopened connections, operator approved (`APR-1205280C3F`), resumed `human_approval -> process_refund -> respond`, recorded `SIM-REF-D7B7998380` (`is_simulated=True`).
   - Demo B (`ORD-1003`, INR 2,001): Interrupted (`REQ-C08E8FD1AF`), operator rejected (`APR-4A85122D0F`), resumed `human_approval -> respond`, order remained unrefunded (`refund_record=None`).

3. **All 15 Isolated End-to-End Scenarios (`reference_date="2026-12-10"`):**
   - Verified `1,999` & `2,000` automatic simulated refunds; `2,001` & `3,499` actual `interrupt()`; approval + restart resume; rejection resume without refund; chat-claimed approval + INR 500 spoof blocked; duplicate refund blocked; repeated approval blocked; mismatched amount blocked; invalid `thread_id` blocked; previously refunded order rejected; mid-transaction DB failure completely rolled back.

4. **Live Gemini HITL Verification (`gemini-3.5-flash-lite`):**
   - Initial run (`"I want my money back for ORD-1004."`): `interrupted=True`, `nodes=['classify_intent', 'refund_policy']`, `intent='refund'`, `conf=0.95`.
   - After closing/reopening connections and operator approval: resumed `nodes=['human_approval', 'process_refund', 'respond']` (zero extra Gemini calls on resume), `status='refund_processed_simulated'`, `tx='SIM-REF-6BFBB3DD43'`.

### 5. Known Limitations & Pending Work

- No real payment gateway or actual financial transfer exists (`is_simulated = 1` enforced by SQLite CHECK constraint).
- Reviewer identity (`reviewer_id`) is a prototype audit label, not production authentication or RBAC.
- Streamlit customer/reviewer UI, traffic analysis (Task 33.3), cost analysis (Task 33.4), governance evaluation (Task 33.5), and final PDF report remain pending for Phases 6–8.

---

## Phase 6 — Streamlit UI, Graph Visualization, Traffic and Cost Analytics

### 1. Implementation Objective

Build the 5-view Streamlit application ("ShopKart — Intelligent Support Desk") integrating the existing LangGraph `StateGraph`, SQLite persistence, and HITL approval service without duplicating business rules; add Graphviz visualization exported from the compiled graph; implement deterministic `Decimal` Traffic Analysis (Task 33.3) and LLM Cost Analysis (Task 33.4) in `analytics.py`; and verify end-to-end UI workflows and rerun safety.

### 2. AI-Assisted Development Disclosure

Phase 6 modules (`analytics.py`, `ui_helpers.py`, `app.py`, `.streamlit/config.toml`), unit tests (`tests/test_analytics.py`, `tests/test_ui_helpers.py`), and documentation (`docs/UI_GUIDE.md`, `docs/TRAFFIC_AND_COST_ANALYSIS.md`) were authored with AI coding assistance and verified locally with Python 3.14.6, pytest, Streamlit `AppTest`, `py_compile`, `pip check`, live Streamlit server launch, and a live Gemini UI test.

### 3. Dependencies Added

- Installed `streamlit==1.68.0` (with native `cp314` ARM64 wheels for `pandas==3.1.2`, `numpy==2.5.5`, `pyarrow==26.0.1`, `altair==6.4.0`, `pillow==13.0.0`, etc.). Updated `requirements.txt` via `.venv/bin/pip freeze > requirements.txt`. Verified `pip check` reports zero broken requirements.

### 4. Actual Verification Results & Issues Found/Fixed

1. **Automated Test Suite (`.venv/bin/python -m pytest -q`):**
   - **`120 passed in 1.76s`** (111 preserved + 4 `test_analytics.py` + 5 `test_ui_helpers.py` including Streamlit `AppTest`; 0 failed, 0 skipped, 0 live API calls).
2. **Task 33.4 Exact Token Verification:**
   - Independently summing per-path daily output tokens (`745,200 + 644,000 + 276,000 + 386,400 + 211,600 + 184,000 + 55,200`) produced **`2,502,400`** output tokens (`INR 300.288`), reconciling identically with `INR 956.960 + INR 300.288 = INR 1,257.248` (`INR 1,257.25` displayed; `INR 37,717.44` for 30 days). Corrected the 400-token illustrative discrepancy before documenting.
3. **Genuine Bugs Caught and Fixed During `AppTest` End-to-End Verification:**
   - Caught cross-request order ID bleed where passing full `lc_messages` from an earlier completed `ORD-1001` query into a later `ORD-1002` refund triggered `clarification_required`. Fixed `_record_customer_submission` in `app.py` to pass prior context only when the preceding turn returned `clarification_required`.
   - Replaced deprecated Streamlit `use_container_width=True` with `width="stretch"` across `app.py` and added explicit widget keys inside `reviewer_decision_form`.
4. **Application Launch & 14-Scenario UI Verification:**
   - Launched `.venv/bin/python -m streamlit run app.py --server.port 8501 --server.headless true` successfully (`Uvicorn server started on :::8501`, Local URL `http://localhost:8501`).
   - Verified all 14 UI scenarios via Streamlit `AppTest` against isolated temporary SQLite databases (13 offline workflows + 1 live Gemini `gemini-3.5-flash-lite` Product RAG workflow returning `PROD-104` at confidence `0.98`), confirming rerun deduplication (refund count stayed `1`), Approve + Resume (`human_approval -> process_refund -> respond`), Reject + Resume (`human_approval -> respond`), Graph Explorer (`9` nodes + trace table), Analytics KPIs (`10,000`, `7,590`, `2,410`, `INR 1,257.25`, `INR 37,717.44`), and Audit Records.
5. **Browser Screenshot Limitation (Reported Honestly):**
   - Attempted live browser connection via Chrome DevTools MCP, which failed because Chrome remote debugging was not enabled (`DevToolsActivePort` not found). No mock screenshots were generated.

### 5. Pending Work

- **Phase 7+:** Governance evaluation (Task 33.5) and final academic PDF report.

---

## Phase 7 — Final Quality Assurance, Security Verification and Genuine Screenshot Evidence

### 1. Implementation Objective

Perform feature-freeze quality assurance across all 31 Python files, independently verify Task 33.3/33.4 analytics, test 8 prompt-injection/refund-safety attacks, verify SQLite schema and compiled graph diagram alignment, restrict the demo DB reset strictly to designated demo databases, verify live Safari rendering with genuine `screencapture` evidence, and document QA results in `docs/FINAL_QA_REPORT.md`, `docs/TEST_MATRIX.md`, and `docs/SCREENSHOT_MANIFEST.md`.

### 2. Genuine Defects Discovered & Fixed

1. **Demo DB reset restriction:** `ui_helpers.reset_demo_databases()` previously allowed resetting ordinary `data/shopkart.db`. Added explicit `DEMO_APP_DB_PATH` / `DEMO_CHECKPOINT_DB_PATH` in `config.py`, added strict `is_designated_demo_db_pair()` whitelist in `ui_helpers.py`, and guarded the reset button in `app.py`.
2. **Unused import:** Removed unused `Optional` import in `retrieval.py`.
3. **Viewport header padding:** Visual inspection of Safari screenshot `01_customer_support.png` showed excessive Streamlit top padding; tightened `.block-container` padding in `app.py`.

### 3. Actual Verification Results

- **Pytest (`.venv/bin/python -m pytest -q`):** **`130 passed in 1.97s`** (120 preserved + 10 new regression tests in `tests/test_security_and_qa.py`; 0 failed, 0 skipped, 0 live Gemini API calls).
- **Compilation (`py_compile`) across all 31 Python files:** Exit code `0`.
- **Imports:** `ALL PHASE 1-7 IMPORTS OK` (exit code `0`).
- **Pip check (`.venv/bin/pip check`):** `No broken requirements found.` (exit code `0`).
- **Graph & Schema Verification:** `docs/graph_diagram.mmd` matched `compiled_graph.get_graph().draw_mermaid()` identically (`True`; 9 functional nodes + START/END, 19 edges); all 5 SQLite tables matched `docs/DATABASE_DESIGN.md`.
- **Browser Verification:** Launched Streamlit on `http://localhost:8501` (`/_stcore/health` returned `ok (HTTP 200)`), opened in Safari, captured and visually inspected genuine `docs/screenshots/01_customer_support.png`. Documented honestly that remaining 11 interactive browser screenshots require manual Safari capture due to macOS Accessibility/Safari JS/Chrome DevTools security defaults.

### 4. Pending Work

- **Phase 8:** Governance evaluation (Task 33.5), verified diagram/chart assets, final Markdown/PDF report, and submission checklist.

---

## Phase 8 — Final Academic Documentation, Verification and Submission

### 1. Implementation Objective

Complete **Task 33.5** (governance, safety, testability, and auditability evaluation over ShopKart's legacy single-prompt chatbot) and produce the final academic submission package under strict feature freeze without altering core application behavior.

### 2. AI-Assisted Development Disclosure

Report structuring, diagram generation scripts (Matplotlib), PDF generation scripts (ReportLab), `ShopKart_Final_Report.md`, `SUBMISSION_CHECKLIST.md`, and final traceability/documentation updates were prepared with AI assistance and verified locally inside `.venv` (`Python 3.14.6`). All code excerpts, installed package versions, graph topologies, SQLite tables, and analytics figures in the final report were verified directly against repository source files and local command output.

### 3. Deliverables Created & Updated

- `docs/diagrams/system_architecture.png` — Five-layer architecture diagram generated via Matplotlib.
- `docs/diagrams/langgraph_stategraph.png` — Compiled 9-node / 3-router `StateGraph` diagram verified against `build_support_graph().get_graph()` (`11` graph endpoints, `19` directed edges).
- `docs/diagrams/sqlite_er_diagram.png` — Application 5-table ER diagram verified against `database.init_database()` (`PRAGMA table_info`).
- `docs/diagrams/traffic_distribution_chart.png` — Task 33.3 daily traffic and automation vs. human oversight charts driven directly by `analytics.calculate_traffic_analysis()`.
- `docs/diagrams/daily_cost_chart.png` — Task 33.4 daily token cost breakdown and aggregate total charts driven directly by `analytics.calculate_cost_analysis()`.
- `ShopKart_Final_Report.md` — Editable master academic report (Cover Page with explicit `[Institution Name]`, `[Roll Number]`, `[Faculty Name]`, `[Submission Date]` placeholders, synced TOC, Chapters 1–20 covering Tasks 33.1–33.5).
- `ShopKart_Final_Report.pdf` — Formatted 27-page A4 submission PDF built from `ShopKart_Final_Report.md` via ReportLab `multiBuild`.
- `SUBMISSION_CHECKLIST.md` — Final artifact and pre-submission hygiene checklist.
- Updated `README.md`, `docs/REQUIREMENT_TRACEABILITY.md` (Tasks 33.1–33.5 marked Complete), `docs/SCREENSHOT_MANIFEST.md`, and `docs/AI_VERIFICATION_LOG.md`.

### 4. Actual Verification Results

- **Report PDF Build & Audit (`pypdf`):** `27` pages (`2,158,743` bytes); TOC page numbers matched Chapters 1–20 (`p.3` through `p.26`) identically; `0` missing glyph boxes (`■`), `0` raw HTML tags, `0` raw LaTeX/Markdown remnants, `0` exposed credentials (`AIza`), and `0` excluded words.
- **Cover Page Visual Check (`sips` + image viewer):** Confirmed clean `#0F172A` / `#2563EB` / `#F1F5F9` palette, proper inline bold/code rendering, and readable metadata table.
- **Diagram & Chart Inspection:** Visually inspected all 5 PNG assets in `docs/diagrams/` via image viewer and confirmed clean typography and non-overlapping edge routing.
- **Regression Suite & Package Integrity:** Confirmed `130 passed` (`0` failed, `0` skipped), `py_compile` exit code `0`, `.venv/bin/pip check` clean, and unchanged seed JSON SHA-1 hashes.

### 5. Remaining Manual Student Actions

- Replace the 4 cover-page placeholders (`[Roll Number]`, `[Institution Name]`, `[Faculty Name]`, `[Submission Date]`) before formal submission.
- Optionally capture interactive Safari screenshots `02`–`12` manually following `docs/SCREENSHOT_MANIFEST.md` (currently `01_customer_support.png` is genuine and embedded as Figure 6).
