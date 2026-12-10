# Traffic & LLM Cost Analysis — Tasks 33.3 and 33.4 (`analytics.py`)

> **Important Disclosure:** All figures in this document are **modeled academic projections** calculated dynamically with Python `Decimal` arithmetic from the original Case Study 33 parameters in `config.py`. They do **not** represent live Gemini API billing or actual SQLite prototype usage counts.

---

## 1. Original Case Study 33 Assumptions (`config.py`)

- **Daily support chats:** `10,000`
- **Confidence threshold:** `0.7`
- **Low-confidence traffic (routed to human FIRST):** `8%`
- **Remaining high-confidence traffic:** `92%` (`9,200` chats/day)
- **Intent distribution (among high-confidence chats, totaling `100%`):**
  - `order_status`: `45%`
  - `refund`: `25%`
  - `product_question`: `15%`
  - `complaint`: `10%` *(always escalated to human)*
  - `other`: `5%` *(static help menu)*
- **Refund category split (totaling `100%`):**
  - Up to and including INR 2,000 (`auto_eligible`): `70%`
  - Strictly above INR 2,000 (`human_approval_required`): `30%`
- **Token pricing (INR per 1,000,000 tokens):**
  - Input tokens: `INR 40`
  - Output tokens: `INR 120`

---

## 2. Task 33.3 — Traffic Formulas & Complete Calculation Table

### Formulas
1. $\text{Low-confidence handoffs} = N \times 0.08$
2. $\text{High-confidence chats} = N - \text{Low-confidence handoffs} = N \times 0.92$
3. $\text{Intent volume} = \text{High-confidence chats} \times \text{Intent share}$
4. $\text{Automatic refund category} = \text{Total refunds} \times 0.70$; $\text{Refund approval requests} = \text{Total refunds} \times 0.30$
5. $\text{Direct human handoffs} = \text{Low-confidence handoffs} + \text{Complaint handoffs}$
6. $\text{Total human involvement} = \text{Direct human handoffs} + \text{Refund approval requests}$
7. $\text{Automated paths} = \text{Order status} + \text{Automatic refund} + \text{Product question} + \text{Other}$

### Daily Traffic Table (`N = 10,000` chats/day)

| Routing Path | Category | Calculation | Daily Volume | Share of Total |
|---|---|---|---:|---:|
| Low-confidence handoff | Human Handoff | `10,000 × 8%` | `800` | `8.00%` |
| Order status | Automated | `9,200 × 45%` | `4,140` | `41.40%` |
| Automatic refund (`<= INR 2,000`) | Automated | `(9,200 × 25%) × 70%` | `1,610` | `16.10%` |
| Refund approval (`> INR 2,000`) | Human Approval | `(9,200 × 25%) × 30%` | `690` | `6.90%` |
| Product question | Automated | `9,200 × 15%` | `1,380` | `13.80%` |
| Complaint handoff | Human Handoff | `9,200 × 10%` | `920` | `9.20%` |
| Other (help menu) | Automated | `9,200 × 5%` | `460` | `4.60%` |
| **Total (Reconciled)** | — | **Sum of all 7 paths** | **`10,000`** | **`100.00%`** |

### Summary KPIs (`N = 10,000`)
- **High-confidence requests:** `9,200`
- **Total refund requests:** `2,300` (`1,610` modeled automatic category + `690` approval review requests)
- **Direct human handoffs:** `1,720` (`800` low-confidence + `920` complaints)
- **Refund approval requests:** `690` *(requests requiring review, not guaranteed approvals)*
- **Total human involvement:** `2,410` (**`24.1%`**)
- **Automated paths:** `7,590` (**`75.9%`** automation rate)

---

## 3. Task 33.4 — Token Assumptions, Formulas & Complete Cost Table

### Cost Formulas (Exact `Decimal`, No Premature Rounding)
$$\text{Cost per conversation} = \left(\frac{\text{Input tokens}}{1{,}000{,}000} \times 40\right) + \left(\frac{\text{Output tokens}}{1{,}000{,}000} \times 120\right)$$
$$\text{Daily path cost} = \text{Daily path volume} \times \text{Cost per conversation}$$

### Per-Path Token & Cost Table (`N = 10,000`, `30` days)

| Path | Daily Volume | Input / Chat | Output / Chat | Daily Input Tokens | Daily Output Tokens | Cost / Chat (INR) | Daily Cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Order status | `4,140` | `1,800` | `180` | `7,452,000` | `745,200` | `0.0936` | `387.504` |
| Automatic refund | `1,610` | `4,000` | `400` | `6,440,000` | `644,000` | `0.2080` | `334.880` |
| Refund approval | `690` | `4,000` | `400` | `2,760,000` | `276,000` | `0.2080` | `143.520` |
| Product question | `1,380` | `3,100` | `280` | `4,278,000` | `386,400` | `0.1576` | `217.488` |
| Complaint handoff | `920` | `1,500` | `230` | `1,380,000` | `211,600` | `0.0876` | `80.592` |
| Low-confidence handoff | `800` | `1,500` | `230` | `1,200,000` | `184,000` | `0.0876` | `70.080` |
| Other | `460` | `900` | `120` | `414,000` | `55,200` | `0.0504` | `23.184` |
| **Total** | **`10,000`** | — | — | **`23,924,000`** | **`2,502,400`** | — | **`1,257.248`** |

### Verified Daily & Monthly Totals
- **Total daily input tokens:** `23,924,000` → Input cost = `INR 956.960`
- **Total daily output tokens:** **`2,502,400`** → Output cost = **`INR 300.288`**
  - *Verification note:* Summing exact per-path output tokens (`745,200 + 644,000 + 276,000 + 386,400 + 211,600 + 184,000 + 55,200`) yields exactly `2,502,400` tokens (`INR 300.288`), which reconciles identically with the per-path cost sum: `956.960 + 300.288 = INR 1,257.248`. (An illustrative figure of `2,502,800` / `INR 300.336` would have summed to `INR 1,257.296`, a 400-token / INR 0.048 discrepancy; our `analytics.py` uses the exact authoritative per-path sums.)
- **Exact combined daily LLM cost:** **`INR 1,257.248`** (displayed: **`INR 1,257.25`**)
- **30-day monthly LLM cost:** **`INR 37,717.44`** (`1,257.248 × 30`)
- **Average LLM cost per chat:** **`INR 0.1257248`**

---

## 4. Assumptions & Limitations

- Case Study 33 does not define a separate token budget for the human approval step; both automatic (`1,610`) and human-approval (`690`) refund categories use the prescribed refund profile (`4,000` input / `400` output tokens).
- `1,610` automatic refunds and `690` refund approvals represent modeled traffic categories rather than guaranteed approved or completed payouts.
- In our actual Phase 6 prototype, `other_help_menu` and deterministic order/refund responses avoid unnecessary LLM calls; the academic cost model preserves the original Case Study 33 per-path token table verbatim for comparability.
- For custom daily volumes entered in the Streamlit dashboard, `analytics.py` reports exact `Decimal` expected volumes so all paths reconcile strictly to the user-supplied daily chat count.
