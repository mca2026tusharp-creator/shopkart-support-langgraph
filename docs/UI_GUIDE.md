# UI Guide — ShopKart Intelligent Support Desk (`app.py`)

## 1. Application Startup

From the project root:

```bash
.venv/bin/python -m streamlit run app.py
```

By default, the application opens at `http://localhost:8501` using local SQLite files `data/shopkart.db` and `data/shopkart_checkpoints.db` (both excluded from Git via `.gitignore`). To run against an isolated temporary demo database without touching default files:

```bash
SHOPKART_APP_DB=/tmp/shopkart_demo.db SHOPKART_CKPT_DB=/tmp/shopkart_ckpt.db \
  .venv/bin/python -m streamlit run app.py
```

---

## 2. Visual Identity & Navigation

Configured in `.streamlit/config.toml` with a wide layout and clean enterprise palette:
- **Primary / Accent:** Midnight Navy (`#0F172A`), Royal Blue (`#2563EB`)
- **Surfaces:** White (`#FFFFFF`), Slate White (`#F1F5F9`)
- **Status Badges:** Success Green (`#16A34A`), Pending Amber (`#D97706`), Error Red (`#DC2626`)

The sidebar provides five views:
1. **Customer Support** — Interactive chat, quick viva queries, diagnostics, and reviewer outcome refresh.
2. **Human Approval Desk** — Separate prototype operator review queue, confirmation form, and resume recovery.
3. **Graph Explorer** — Actual compiled LangGraph visualization (Graphviz DOT + Mermaid source), 9-node table, and runtime trace table.
4. **Traffic & Cost Analytics** — Task 33.3 traffic and Task 33.4 LLM token cost dashboard (strictly separated from actual SQLite counts).
5. **Audit Records** — Read-only SQLite tables for Orders, Refund Requests, Approvals, Simulated Refunds, and Audit Events with CSV exports.

---

## 3. Live Gemini vs. Offline Demonstration Mode

- **Live Gemini (Default when `GOOGLE_API_KEY` is set in `.env`):** Executes real structured classification and grounded RAG generation on `gemini-3.5-flash-lite`. Never silently falls back to mocks on API failure.
- **Offline Demonstration (Explicitly Selected):** Runs the complete compiled LangGraph `StateGraph`, SQLite persistence, and `interrupt()`/`Command(resume=...)` workflow using the explicitly labelled offline mock classifier (`use_offline_mock=True`) without consuming Gemini API quota.

---

## 4. Customer Support Workflow

1. Enter a message in the chat input or select one of the 7 quick demonstration queries.
2. Each request receives a unique `thread_id` and executes through `graph.open_support_graph()` → `graph.run_support_graph()`.
3. Independent requests do not leak earlier order IDs into new requests; prior conversation history is passed only when the previous turn explicitly returned `clarification_required`.
4. The diagnostics panel displays actual `intent`, **LLM-reported confidence** (explicitly labelled as not a calibrated probability), verified `order_id`, verified `refund_amount`, `source_ids`, retrieved excerpts, and executed node path.
5. For eligible refunds `> INR 2,000` (e.g., `ORD-1004` at INR 3,499), execution suspends at `human_approval` via LangGraph `interrupt()`, displaying the interruption payload and noting that `respond` has **not** executed yet.
6. After an operator acts in the Human Approval Desk, clicking **Check Reviewer Decision & Refresh Outcome** reads the authoritative resumed state from SQLite + LangGraph checkpoint.

---

## 5. Operator Reviewer Workflow (Human Approval Desk)

1. Navigate to **Human Approval Desk** to inspect actual pending requests loaded live from SQLite (`approval_service.get_pending_approvals()`).
2. Select a pending request, enter a `Reviewer Identifier` and required `Decision Reason`, choose `approved` or `rejected`, and check the explicit confirmation box before submitting.
3. Submission persists the decision in `approvals` and immediately resumes the original `thread_id` via `Command(resume=...)`.
4. If a decision was persisted before a temporary resume interruption, the **Retry Graph Resume** recovery section resumes the saved checkpoint without creating a duplicate approval record.

---

## 6. Viva Demonstration Procedure & Demo Reset

Recommended viva walkthrough (with demo reference date `2026-12-10`):
1. **Order Status:** Run `"Where is my order ORD-1001?"` → verified order response.
2. **Product RAG:** Run `"What warranty does the PulseFit Smartwatch S3 have?"` → grounded answer citing `PROD-104`.
3. **Automatic Refund (<= INR 2,000):** Run `"I want a refund for ORD-1002."` → simulated automatic refund recorded in SQLite.
4. **High-Value Interrupt (> INR 2,000):** Run `"I want a refund for ORD-1004."` → pauses at `human_approval` (`pending_human_approval`).
5. **Operator Approval & Resume:** Open **Human Approval Desk**, approve `ORD-1004`, observe resumed path `human_approval → process_refund → respond` and `SIM-REF-...` transaction ID.
6. **Graph Explorer, Analytics & Audit Records:** Inspect highlighted Graphviz trace, Task 33.3/33.4 projections (`10,000` chats, `INR 1,257.25/day`), and read-only SQLite audit tables.

To reset a demo session cleanly for a fresh viva run, expand **Demo Database Reset (Explicit)** in the sidebar, check the confirmation box, and click **Reset Demo Databases**. Reset is strictly restricted to `.db` files inside the active data directory and never runs automatically on startup.

---

## 7. Prototype Limitations

- Academic prototype only—not connected to any real ShopKart payment gateway, logistics API, or live support desk.
- All recorded refunds are simulated (`is_simulated = 1`).
- Reviewer identifiers provide audit logging only and do not implement production authentication or RBAC.
- Local browser screenshot capture via Chrome DevTools MCP was unavailable during automated verification because Chrome remote debugging (`DevToolsActivePort`) was not enabled; full UI execution was verified via Streamlit server startup and 14-scenario `AppTest` runs.
