# Submission Checklist — ShopKart Case Study 33

**Project:** ShopKart — Intelligent Support Desk  
**Case Study:** 33 — Designing a LangGraph State Graph for Support Routing  
**Subject:** Agentic AI Foundations (Course Outcome: CO3, Session 10)  
**Programme:** Master of Computer Applications (MCA) — Semester I (2026–2027)  
**Student:** Tushar Pandey  

---

## 1. Final Academic Submission Deliverables

- [x] **Master Markdown Report:** `ShopKart_Final_Report.md` (Cover Page, synced Table of Contents, Chapters 1–20 covering Tasks 33.1–33.5)
- [x] **Submission PDF Report:** `ShopKart_Final_Report.pdf` (27 A4 pages, clean typography, embedded verified diagrams and charts, exact TOC page numbers verified with `pypdf`)
- [x] **Submission Checklist:** `SUBMISSION_CHECKLIST.md` (this document)
- [x] **Project Overview:** `README.md` (updated for Phase 8 completion)

---

## 2. Verified Source Modules (`Python 3.14.6`)

- [x] `state.py` — `SupportState` (`TypedDict`), `add_messages`, `append_trace`, `create_initial_state()`
- [x] `config.py` — Case Study 33 constants, traffic/token assumptions, Gemini model setting (`gemini-3.5-flash-lite`), DB path config
- [x] `llm.py` — `ChatGoogleGenerativeAI` setup, API key validation, bounded retries, timeout handling
- [x] `classifier.py` — Pydantic `ClassificationResult`, deterministic escalation rules (`confidence < 0.7`, `complaint`, failure sentinel), explicit offline mock mode
- [x] `tools.py` — Order lookup omitting internal `customer_id`, customer-context order ID validation
- [x] `retrieval.py` — Local lexical TF-IDF + cosine similarity retrieval (`products.json`, `refund_policy.json`), grounded Gemini generation & source-ID validation
- [x] `refund_service.py` — Deterministic `Decimal` eligibility engine and strict `INR 2,000` approval boundary
- [x] `database.py` — 5-table SQLite schema (`orders`, `refund_requests`, `approvals`, `refunds`, `audit_logs`), `PRAGMA foreign_keys = ON`, integer paise storage, atomic `BEGIN IMMEDIATE` transactions
- [x] `approval_service.py` — Operator-side pending queue, approval/rejection recording, validation & replay prevention
- [x] `routing.py` — Three deterministic conditional routers (`route_after_classification`, `route_after_refund_policy`, `route_after_human_approval`)
- [x] `nodes.py` — All 9 LangGraph node functions (including idempotent `human_approval` `interrupt()` / `Command(resume=...)` and guarded `process_refund`)
- [x] `graph.py` — Compiled `StateGraph`, `SqliteSaver` checkpointer context manager, streaming execution & trace collector
- [x] `demo_hitl.py` — Standalone offline HITL console demonstration script
- [x] `analytics.py` — Deterministic `Decimal` Task 33.3 traffic engine and Task 33.4 cost engine
- [x] `ui_helpers.py` — Compiled Graphviz DOT export, read-only SQLite audit helpers, safe designated demo-DB reset guard
- [x] `app.py` & `.streamlit/config.toml` — 5-view Streamlit UI (`ShopKart — Intelligent Support Desk`)

---

## 3. Seed & Knowledge Datasets (`data/`)

- [x] `data/orders.json` — 14 fictional orders (`ORD-1001` to `ORD-1014`, including `1999`, `2000`, `2001`, `3499` boundary orders), confirmed unchanged via SHA-1
- [x] `data/products.json` — 10 fictional products (`PROD-101` to `PROD-110`), confirmed unchanged via SHA-1
- [x] `data/refund_policy.json` — 7 policy sections (`POL-01` to `POL-07`) clearly distinguishing Case Study 33 rules from prototype assumptions, confirmed unchanged via SHA-1

---

## 4. Automated Verification Suite (`tests/`)

- [x] All 15 test modules present and verified (`tests/test_state.py`, `test_data.py`, `test_llm.py`, `test_classifier.py`, `test_tools.py`, `test_retrieval.py`, `test_refund_service.py`, `test_routing.py`, `test_graph.py`, `test_database.py`, `test_approval_service.py`, `test_hitl.py`, `test_analytics.py`, `test_ui_helpers.py`, `test_security_and_qa.py`)
- [x] Full suite execution: `130 passed` (`0 failed`, `0 skipped`, isolated temporary SQLite databases)
- [x] Bytecode compilation (`py_compile`) clean across all root modules and test files
- [x] Dependency check (`.venv/bin/pip check`) clean (`No broken requirements found.`)

---

## 5. Technical Documentation, Diagrams & Visual Evidence (`docs/`)

- [x] Core specifications: `docs/STATE_DEFINITION.md`, `docs/INTENT_CLASSIFICATION.md`, `docs/TOOLS_AND_RAG.md`, `docs/GRAPH_ARCHITECTURE.md`, `docs/graph_diagram.mmd`, `docs/HUMAN_IN_THE_LOOP.md`, `docs/DATABASE_DESIGN.md`, `docs/UI_GUIDE.md`, `docs/TRAFFIC_AND_COST_ANALYSIS.md`
- [x] QA & audit logs: `docs/FINAL_QA_REPORT.md`, `docs/TEST_MATRIX.md` (`QA-01`–`QA-30`), `docs/REQUIREMENT_TRACEABILITY.md`, `docs/AI_VERIFICATION_LOG.md`, `docs/SCREENSHOT_MANIFEST.md`
- [x] Diagrams & Charts (`docs/diagrams/`):
  - `system_architecture.png`
  - `langgraph_stategraph.png`
  - `sqlite_er_diagram.png`
  - `traffic_distribution_chart.png`
  - `daily_cost_chart.png`
- [x] Genuine Safari UI capture: `docs/screenshots/01_customer_support.png` (embedded as Figure 6 in Chapter 15; `02`–`12` remain honestly marked Pending Manual Capture)

---

## 6. Case Study 33 Requirement Coverage Verification

- [x] **Task 33.1 (4 Marks):** `SupportState` (`TypedDict`), 8 mandatory fields, reducers, and field ownership table documented in Chapter 6 (`state.py`, `docs/STATE_DEFINITION.md`)
- [x] **Task 33.2 (5 Marks):** 9-node `StateGraph`, 3 conditional routers, routing pseudocode, compiled Mermaid/PNG diagram, and HITL `interrupt()`/`Command(resume=...)` documented in Chapters 7 & 10
- [x] **Task 33.3 (3 Marks):** Modeled `10,000` daily chat routing reconciliation (`7,590` automated `75.9%` vs. `2,410` human `24.1%`) verified and documented in Chapter 12
- [x] **Task 33.4 (3 Marks):** Exact `Decimal` token/cost calculation (`23,924,000` input tokens, `2,502,400` output tokens, `INR 1,257.248` / `INR 1,257.25` per day, `INR 37,717.44` per 30 days) verified and documented in Chapter 13
- [x] **Task 33.5 (3 Marks):** Governance, deterministic safety, testability, and auditability evaluation against ShopKart's legacy single-prompt chatbot documented in Chapter 14

> *Note:* This checklist verifies documented coverage of all five Case Study 33 tasks across code, tests, and the final report; final grading remains strictly at the evaluating faculty's discretion.

---

## 7. Security & Environment Hygiene Verification

- [x] `.env` excluded via `.gitignore` (never included in submission archive or repository)
- [x] `.env.example` contains only `GOOGLE_API_KEY=` with no real credential
- [x] Zero API key strings (`AIza...`) across all source files, tests, Markdown docs, diagrams, screenshots, and `ShopKart_Final_Report.pdf`
- [x] Generated SQLite databases (`*.db`) and `.venv/` excluded via `.gitignore`
- [x] Pinned dependency manifest recorded in `requirements.txt`

---

## 8. Pre-Submission Manual Actions Required by Student

Before uploading or printing your final submission archive:

1. **Fill in the 4 Cover Page Placeholders** in `ShopKart_Final_Report.md` (and re-export `ShopKart_Final_Report.pdf` if updated):
   - `[Roll Number]`
   - `[Institution Name]`
   - `[Faculty Name]`
   - `[Submission Date]`
2. **Optional — Capture Remaining Interactive Screenshots (`02`–`12`):** If interactive view captures are desired alongside `01_customer_support.png`, follow the exact Safari capture procedure in `docs/SCREENSHOT_MANIFEST.md` using an isolated demo database (`SHOPKART_APP_DB=data/shopkart_demo.db SHOPKART_CKPT_DB=data/shopkart_demo_checkpoints.db`).
3. **Exclude Local Secrets & Environments:** When creating any `.zip` submission archive, exclude `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, and local `data/*.db` runtime files.
