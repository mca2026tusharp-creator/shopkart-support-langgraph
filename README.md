# ShopKart Customer Support — LangGraph State Graph

Academic case study project for **ITM Skills University — MCA Semester I**.

- **Subject:** Agentic AI Foundations
- **Case Study:** 33 — Designing a LangGraph State Graph for Support Routing
- **Course Outcome:** CO3 (Session 10)

---

## Problem Statement Summary

ShopKart is a fictional e-commerce platform handling **10,000 customer support chats per day**. Its existing single-prompt chatbot mixes classification, data lookup, and policy decisions into one prompt, which occasionally causes incorrect refunds and makes step-by-step testing impossible.

## Project Objectives

Build a controlled, testable LangGraph customer support system with:

1. Explicit typed state management (`SupportState`).
2. Deterministic conditional routing based on intent, confidence, and refund amount.
3. Structured tool lookups, retrieval-augmented generation (RAG) for product/policy questions, and human-in-the-loop approval for high-value refunds.
4. Transparent traffic, token-cost, and governance analysis backed by the original case study rules.

---

## Original Case Study Business Rules

- **Daily volume:** 10,000 support chats.
- **Confidence gate:** Any chat with classifier confidence `< 0.7` is escalated to a human (`8%` of total traffic).
- **Intent distribution (remaining 92% confident chats):**
  - `order_status`: 45%
  - `refund`: 25%
  - `product_question`: 15%
  - `complaint`: 10% (always escalated to a human)
  - `other`: 5% (receives a help menu)
- **Refund approval policy:**
  - Eligible refunds `<= INR 2,000`: automatic processing (`70%` of refunds).
  - Eligible refunds `> INR 2,000`: mandatory human approval (`30%` of refunds).
- **Token pricing:** INR 40 per 1M input tokens; INR 120 per 1M output tokens.
- **Per-path token assumptions:**
  - `order_status`: 1,800 input / 180 output
  - `refund`: 4,000 input / 400 output
  - `product_question`: 3,100 input / 280 output
  - `human_handoff`: 1,500 input / 230 output
  - `other`: 900 input / 120 output

---

## Current Technology Stack

### Installed (Phases 1–6)
- **Python:** 3.14.6 (project-local `.venv`)
- **LangGraph & Persistence:** `langgraph==1.3.1`, `langchain-core==1.9.3`, `langgraph-checkpoint-sqlite==3.1.3` (`SqliteSaver`), built-in `sqlite3`
- **Gemini Integration:** `langchain-google-genai==4.6.0` (`google-genai==3.9.0`), model `gemini-3.5-flash-lite`
- **Retrieval:** Local pure-Python lexical TF-IDF (standard library; zero extra dependencies)
- **UI & Analytics:** `streamlit==1.68.0`, `pandas==3.1.2`, `altair==6.4.0`
- **Structured Validation:** `pydantic==2.14.4`
- **Environment config:** `python-dotenv==1.2.4`
- **Testing:** `pytest==9.2.0` (including Streamlit `AppTest`)

---

## Setup Instructions

```bash
# 1. Create and populate the virtual environment
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Configure your Gemini API key locally (never commit .env)
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=<your_key>

# 3. Run the deterministic automated test suite (uses temp SQLite DBs & mocks; zero API quota)
.venv/bin/python -m pytest -v

# 4. Run the offline console Human-in-the-Loop approval demo (uses an isolated temp DB)
.venv/bin/python demo_hitl.py

# 5. Launch the ShopKart Streamlit Intelligent Support Desk
.venv/bin/python -m streamlit run app.py
```

---

## Project Structure (Phase 8 — Final)

```text
.
├── .streamlit/
│   └── config.toml                 # Enterprise theme (#0F172A, #2563EB, #F1F5F9, #FFFFFF)
├── app.py                          # 5-view Streamlit UI (ShopKart — Intelligent Support Desk)
├── ui_helpers.py                   # Graphviz export, SQLite audit readers, HITL UI wrappers
├── analytics.py                    # Deterministic Decimal Traffic (33.3) & Cost (33.4) engine
├── state.py                        # Task 33.1 SupportState (8 mandatory + serializable optional fields)
├── config.py                       # Case Study 33 constants, DB paths & Gemini config
├── llm.py                          # Gemini LLM initialization & error handling
├── classifier.py                   # Pydantic ClassificationResult & classify_intent logic
├── tools.py                        # Order lookup (SQLite-authoritative / JSON standalone) & ID validation
├── retrieval.py                    # Local TF-IDF lexical RAG & grounded Gemini generation
├── refund_service.py               # Deterministic Decimal refund eligibility engine
├── database.py                     # 5-table SQLite persistence, integer paise & atomic simulated refunds
├── approval_service.py             # Operator-side approval/rejection service & validation
├── routing.py                      # Three deterministic conditional routing functions
├── nodes.py                        # Nine LangGraph node functions (including interrupt() HITL)
├── graph.py                        # Compiled StateGraph, SqliteSaver checkpointer & resume runner
├── demo_hitl.py                    # Console HITL interrupt/approval/resume demonstration
├── data/
│   ├── orders.json                 # 14 fictional seed orders (immutable seed data)
│   ├── products.json               # 10 fictional sample products
│   └── refund_policy.json          # Structured refund policy (mandatory + demo rules)
├── tests/
│   ├── test_state.py               # SupportState & execution_trace reducer tests
│   ├── test_data.py                # Dataset & business rule constant tests
│   ├── test_llm.py                 # Gemini configuration & error handling tests
│   ├── test_classifier.py          # Deterministic mocked classification & safety tests
│   ├── test_tools.py               # Order lookup & reference validation tests
│   ├── test_retrieval.py           # TF-IDF RAG & grounded generation tests
│   ├── test_refund_service.py      # Deterministic refund eligibility & boundary tests
│   ├── test_routing.py             # Conditional routing tests (all 3 routing points)
│   ├── test_graph.py               # Compiled StateGraph & safety tests
│   ├── test_database.py            # SQLite schema, FKs, concurrency & rollback tests
│   ├── test_approval_service.py    # Operator approval, mismatch & replay tests
│   ├── test_hitl.py                # Real LangGraph interrupt, restart & Command(resume) tests
│   ├── test_analytics.py           # Task 33.3 traffic & Task 33.4 Decimal cost tests
│   ├── test_ui_helpers.py          # UI helper, Graphviz, recovery & Streamlit AppTest tests
│   └── test_security_and_qa.py     # Phase 7 prompt-injection, independent analytics & QA regression tests
├── docs/
│   ├── STATE_DEFINITION.md         # Task 33.1 state schema & ownership
│   ├── INTENT_CLASSIFICATION.md    # Phase 2 Gemini classifier design & live results
│   ├── TOOLS_AND_RAG.md            # Phase 3 order tools, TF-IDF RAG & refund rules
│   ├── GRAPH_ARCHITECTURE.md       # Task 33.2 graph architecture & routing pseudocode
│   ├── graph_diagram.mmd           # Updated Mermaid diagram exported from compiled StateGraph
│   ├── HUMAN_IN_THE_LOOP.md        # Phase 5 LangGraph interrupt/resume & approval safety
│   ├── DATABASE_DESIGN.md          # Phase 5 SQLite 5-table schema, ER diagram & ACID guarantees
│   ├── UI_GUIDE.md                 # Phase 6 Streamlit user & operator guide
│   ├── TRAFFIC_AND_COST_ANALYSIS.md # Tasks 33.3 & 33.4 formulas, tables & verified totals
│   ├── FINAL_QA_REPORT.md          # Phase 7 QA audit, security verification & fixes
│   ├── TEST_MATRIX.md              # 30-scenario functional QA matrix (QA-01 to QA-30)
│   ├── SCREENSHOT_MANIFEST.md      # Genuine Safari screenshot inventory & manual capture guide
│   ├── diagrams/
│   │   ├── system_architecture.png   # 5-layer system architecture diagram
│   │   ├── langgraph_stategraph.png  # Compiled 9-node StateGraph diagram
│   │   ├── sqlite_er_diagram.png     # 5-table SQLite ER diagram
│   │   ├── traffic_distribution_chart.png # Task 33.3 traffic visualization
│   │   └── daily_cost_chart.png      # Task 33.4 daily cost visualization
│   ├── screenshots/
│   │   └── 01_customer_support.png # Genuine Safari capture of Customer Support UI
│   ├── REQUIREMENT_TRACEABILITY.md # Requirement matrix for Tasks 33.1–33.5
│   └── AI_VERIFICATION_LOG.md      # Honest log of Phase 1–8 commands and test results
├── ShopKart_Final_Report.md        # Master academic report (Chapters 1–20, Tasks 33.1–33.5)
├── ShopKart_Final_Report.pdf       # Submission-ready 27-page A4 academic PDF report
├── SUBMISSION_CHECKLIST.md         # Pre-submission verification and asset checklist
├── .env.example                    # Placeholder for GOOGLE_API_KEY (no secret stored)
├── .gitignore                      # Excludes .env, .venv/, and generated *.db files
├── requirements.txt                # Pinned dependencies (including streamlit & pandas)
└── README.md
```

---

## Current Implementation Status

- **Phase 1 — Project Foundation & Typed State Definition:** **Completed** (Task 33.1 complete).
- **Phase 2 — Gemini Integration & Intent Classification:** **Completed** (`gemini-3.5-flash-lite`, Pydantic structured output, deterministic safety).
- **Phase 3 — Order Tools, RAG & Refund Eligibility:** **Completed** (`tools.py`, local TF-IDF `retrieval.py`, exact `Decimal` `refund_service.py`).
- **Phase 4 — LangGraph StateGraph Architecture & Conditional Routing:** **Completed** (9-node compiled `StateGraph`, 3 routers, streaming traces, Mermaid diagram).
- **Phase 5 — Human-in-the-Loop Approval, Persistence & Refund Safety:** **Completed** (Task 33.2 complete: `interrupt()`/`Command(resume)`, `SqliteSaver`, 5-table SQLite DB, `approval_service.py`).
- **Phase 6 — Streamlit UI, Graph Visualization, Traffic & Cost Analytics:** **Completed** (Tasks 33.3 & 33.4 complete).
- **Phase 7 — Final QA, Security Verification & Visual Evidence:** **Completed** (Feature freeze active).
  - Hardened demo database reset to designated demo DBs only, tested 8 prompt-injection scenarios, independently verified Task 33.3/33.4 math, completed 30-scenario QA test matrix (`docs/TEST_MATRIX.md`), verified live Safari launch + genuine screenshot (`docs/screenshots/01_customer_support.png`), and passed **130 automated tests** (`pip check` clean).
- **Phase 8 — Final Academic Documentation, Verification & Submission:** **Completed** (Task 33.5 complete; Feature freeze active).
  - Generated verified diagrams and charts (`docs/diagrams/*.png`), authored `ShopKart_Final_Report.md` (Chapters 1–20), compiled and audited 27-page `ShopKart_Final_Report.pdf`, created `SUBMISSION_CHECKLIST.md`, and completed Tasks 33.1–33.5 traceability.

## Development Phases

1. **Phase 1 (Completed):** Project foundation, `SupportState` (Task 33.1), configuration constants, sample datasets, and baseline tests.
2. **Phase 2 (Completed):** Gemini LLM integration (`llm.py`), structured intent classifier (`classifier.py`), confidence-based escalation safety, and offline testing support.
3. **Phase 3 (Completed):** Order lookup tools (`tools.py`), lexical TF-IDF RAG & grounded generation (`retrieval.py`), and deterministic refund eligibility engine (`refund_service.py`).
4. **Phase 4 (Completed):** Compiled LangGraph `StateGraph` (`graph.py`), 9 nodes (`nodes.py`), 3 conditional routers (`routing.py`), streaming traces, Mermaid diagram, and routing pseudocode.
5. **Phase 5 (Completed):** Genuine LangGraph HITL `interrupt()`/`Command(resume=...)`, `SqliteSaver` checkpoints, 5-table SQLite persistence, operator `approval_service.py`, guarded simulated refund execution, and `demo_hitl.py` (Task 33.2 complete).
6. **Phase 6 (Completed):** 5-view Streamlit UI (`app.py`), Graphviz Explorer, Traffic Analysis (Task 33.3), LLM Cost Analysis (Task 33.4), and SQLite Audit Records.
7. **Phase 7 (Completed):** Feature-freeze QA audit, security & prompt-injection verification, 30-scenario test matrix, and native macOS Safari verification.
8. **Phase 8 (Completed):** Governance evaluation (Task 33.5), verified diagram/chart assets, `ShopKart_Final_Report.md`, 27-page `ShopKart_Final_Report.pdf`, and `SUBMISSION_CHECKLIST.md`.

---

## Prototype Limitations

- All customer, order, and product records are fictional; no real payment gateway or financial transfer exists (all recorded refunds are explicitly marked `is_simulated = 1`).
- Reviewer `reviewer_id` identifies an operator for audit logging only—this prototype does not implement production reviewer authentication, RBAC, or customer authentication.
- Task 33.3 and Task 33.4 analytics are modeled academic projections from Case Study 33 assumptions and are strictly separated from actual SQLite prototype usage counts.
- Remaining interactive browser screenshots (`02`–`12` in `docs/SCREENSHOT_MANIFEST.md`) are marked Pending Manual Capture due to macOS automation security boundaries.
