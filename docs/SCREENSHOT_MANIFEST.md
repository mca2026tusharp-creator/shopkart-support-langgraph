# Screenshot Evidence Manifest — Phase 7

This manifest records genuine browser screenshots captured from the running Streamlit application (`ShopKart — Intelligent Support Desk` at `http://localhost:8501`) and documents any screenshots pending manual capture honestly. No mock or fabricated screenshots are included.

---

## 1. Captured Screenshots (Available)

| Filename | Path | Application Page | Scenario Demonstrated | Execution Mode | Workflow Status | Expected Evidence Visible | Actual Visual Inspection Result |
|---|---|---|---|---|---|---|---|
| `01_customer_support.png` | `docs/screenshots/01_customer_support.png` | Customer Support | Initial Customer Support landing interface in native macOS Safari (`http://localhost:8501`) | Live Gemini (`gemini-3.5-flash-lite`) active in sidebar | Ready (initial state) | Sidebar navigation (5 views), Live Gemini / Offline mode selector, Prototype Disclosures, Conversation area, Quick Demonstration Queries (7 buttons), chat input, no API key or PII exposed | **Inspected via image viewer:** Clean enterprise light theme (`#F1F5F9` sidebar, `#FFFFFF` main surface), all 5 navigation views and 7 quick queries readable, zero credentials/PII visible. Visual inspection caught excessive top padding pushing the dark header slightly above the initial fold; `.block-container` padding was tightened to `1.5rem` in `app.py` to fix this. |

---

## 2. Screenshots Pending Manual Capture (Blocked by macOS Automation Security Boundaries)

Automated clicking/typing inside Safari or Chrome was honestly blocked by three default OS/browser security settings (none of which were altered automatically):
1. Chrome DevTools MCP: remote debugging not enabled (`DevToolsActivePort` absent).
2. Safari AppleScript JS (`do JavaScript`): `"Allow JavaScript from Apple Events"` disabled in Safari Developer Settings.
3. macOS Accessibility (`System Events` clicks/keystrokes): `osascript is not allowed to send keystrokes (1002)`.

Therefore, the following 11 interactive screenshots are **not fabricated** and are marked **Pending Manual Capture**:

| Filename | Target Page | Scenario to Capture | Status |
|---|---|---|---|
| `02_order_status.png` | Customer Support | Order status query (`Where is my order ORD-1001?`) | Pending Manual Capture |
| `03_product_rag.png` | Customer Support | Product warranty RAG (`What warranty does the PulseFit Smartwatch S3 have?`, citing `PROD-104`) | Pending Manual Capture |
| `04_automatic_refund.png` | Customer Support | Automatic INR 2,000 simulated refund (`I want a refund for ORD-1002.`) | Pending Manual Capture |
| `05_pending_approval.png` | Customer Support | High-value INR 3,499 interruption (`I want a refund for ORD-1004.`, pending payload visible) | Pending Manual Capture |
| `06_approval_desk.png` | Human Approval Desk | Pending high-value requests (`ORD-1004` and `ORD-1003`) listed from SQLite | Pending Manual Capture |
| `07_approved_refund.png` | Human Approval Desk / Customer Support | Approved `ORD-1004` resumed (`human_approval -> process_refund -> respond`, `SIM-REF-...`) | Pending Manual Capture |
| `08_rejected_refund.png` | Human Approval Desk | Rejected `ORD-1003` resumed (`human_approval -> respond`, no refund recorded) | Pending Manual Capture |
| `09_graph_explorer.png` | Graph Explorer | Compiled 9-node Graphviz diagram + actual runtime execution trace table | Pending Manual Capture |
| `10_traffic_analytics.png` | Traffic & Cost Analytics | Task 33.3 KPI cards (`10,000`, `75.9%`, `24.1%`) and daily traffic charts | Pending Manual Capture |
| `11_cost_analytics.png` | Traffic & Cost Analytics | Task 33.4 cost chart, token/cost table (`INR 1,257.25/day`, `INR 37,717.44/mo`), separate SQLite counts | Pending Manual Capture |
| `12_audit_records.png` | Audit Records | Genuine SQLite Orders / Simulated Refunds / Audit Events tables (no `customer_id`) | Pending Manual Capture |

---

## 3. Exact Manual Capture Procedure (macOS Safari)

To capture the remaining 11 genuine screenshots cleanly against an isolated fresh demo database:

```bash
# 1. Start Streamlit with isolated designated demo databases
SHOPKART_APP_DB=data/shopkart_demo.db SHOPKART_CKPT_DB=data/shopkart_demo_checkpoints.db \
  .venv/bin/python -m streamlit run app.py --server.port 8501

# 2. Open in Safari
open -a Safari http://localhost:8501
```

In Safari:
1. Select **Offline demonstration** (or keep **Live Gemini**) in the sidebar.
2. Execute the sequence in Section 2 above (`ORD-1001` status → `PulseFit Smartwatch S3` warranty → `ORD-1002` auto refund → `ORD-1004` pending interrupt → `ORD-1003` pending interrupt → Human Approval Desk approve `ORD-1004` & reject `ORD-1003` → Graph Explorer → Traffic & Cost Analytics → Audit Records).
3. Capture each view cleanly using macOS window screenshot (`Cmd + Shift + 4`, then `Space`, then click the Safari window) and save into `docs/screenshots/<filename>.png`.

---

## 4. Phase 8 Integration Status

- `docs/screenshots/01_customer_support.png` is embedded directly as **Figure 6** in **Chapter 15** of `ShopKart_Final_Report.md` and `ShopKart_Final_Report.pdf`.
- Screenshots `02_order_status.png` through `12_audit_records.png` remain honestly documented as **Pending Manual Capture** without synthetic or mocked UI substitutes.
