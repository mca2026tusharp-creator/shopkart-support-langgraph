# Intent Classification — Phase 2 Design & Verification

## 1. Purpose of Intent Classification

In ShopKart's legacy single-prompt chatbot, intent understanding, order lookups, and refund actions happened inside one prompt, making behavior unpredictable and hard to test.

Phase 2 isolates **intent classification** into a dedicated, testable LangGraph-compatible node (`classify_intent` in `classifier.py`) backed by Gemini structured output (`llm.py`). The classifier extracts only three structured signals—`intent`, `confidence`, and `order_id`—while deterministic Python rules enforce escalation and protect financial fields (`refund_amount`, `approval_status`).

---

## 2. Five Supported Intents

Defined in `state.py` (`IntentType` / `SUPPORTED_INTENTS`) and reused directly in `ClassificationResult`:

1. `order_status` — Questions about tracking, delivery, shipping, or order progress.
2. `refund` — Requests for refunds, returns, or money back.
3. `product_question` — Questions about specifications, availability, warranty, or product features.
4. `complaint` — Explicit complaints, serious dissatisfaction, service disputes, or explicit requests for human assistance.
5. `other` — Greetings, general help requests, and unrelated queries.

---

## 3. Gemini Integration Approach (`llm.py`)

- **SDK & Wrapper:** `langchain-google-genai==4.6.0` (`ChatGoogleGenerativeAI`) over `google-genai==3.9.0`.
- **Credential Management:** `GOOGLE_API_KEY` is loaded from the local `.env` file via `python-dotenv`. Missing or blank keys raise `LLMConfigurationError` without ever printing or exposing secret values.
- **Model Selection (`gemini-3.5-flash-lite`):**
  - During live discovery against the project's API key, `gemini-2.5-flash` returned `404 NOT_FOUND` (no longer available to new users, with Google's API recommending `models/gemini-3.5-flash-lite`).
  - `gemini-3.5-flash-lite` was verified live for both text connectivity and Pydantic structured output under the project's quota.
  - The selected model ID is centralized in `config.py` (`GEMINI_MODEL_NAME = "gemini-3.5-flash-lite"`).
- **Sampling & Timeouts:**
  - `GEMINI_TEMPERATURE = 0.0` is applied automatically for models that accept custom sampling parameters. Because `gemini-3.5-flash-lite` enforces fixed sampling defaults, `llm.py` omits `temperature` for fixed-sampling models to avoid spurious warnings.
  - Request timeout is set to `20.0` seconds (`GEMINI_REQUEST_TIMEOUT_SECONDS`) and retries are strictly bounded (`GEMINI_MAX_RETRIES = 1`, hard-capped at `MAX_ALLOWED_RETRIES = 3`).
- **Import Safety:** Importing `llm.py` never executes any API calls.

---

## 4. Structured Output Schema (`ClassificationResult`)

```python
class ClassificationResult(BaseModel):
    intent: IntentType
    confidence: float = Field(..., ge=0.0, le=1.0)
    order_id: Optional[str] = Field(default=None)
```

Validation rules enforced by Pydantic:
- Rejects any `intent` outside the 5 supported literals.
- Rejects `confidence < 0.0`, `confidence > 1.0`, `NaN`/`inf`, and booleans (`True`/`False`).
- Normalizes blank strings or literal `"null"`/`"None"` values in `order_id` to Python `None`.
- Generated via `llm.with_structured_output(ClassificationResult)` rather than regex-parsing free text.

---

## 5. Classification Prompt Design

`CLASSIFICATION_SYSTEM_PROMPT` in `classifier.py`:
- Defines all five categories concisely.
- Instructs the model to extract `order_id` only when explicitly present in the latest message or prior conversation context, and never invent IDs.
- Instructs the model to assign lower confidence (`< 0.7`) to vague or ambiguous requests.
- Routes explicit requests to speak with a human into `complaint`.
- Wraps customer messages and prior conversation turns inside explicit untrusted-text delimiters and instructs the model to ignore any prompt-injection attempts to alter rules, confidence, escalation, or refund approval.
- Includes 6 brief examples covering all five intents plus one ambiguous query (`"Something is wrong."`).

---

## 6. Confidence Threshold & Deterministic Safety

Business escalation rules live in pure Python (`should_escalate()` and `determine_next_route()`), reusing `config.CONFIDENCE_THRESHOLD` (`0.7`) without duplicating it:

- `confidence < 0.7` → `escalate = True` (e.g., `0.69` escalates).
- `confidence == 0.7` → does **not** trigger low-confidence escalation (`0.70` and `0.71` do not escalate on confidence alone).
- `intent == "complaint"` → `escalate = True` **regardless of confidence** (even at `0.98` or `1.0`).
- `intent is None` (classification failure) → `escalate = True`.

Because `classify_intent` never writes `refund_amount` or `approval_status`, prompt injection in customer messages cannot approve refunds or bypass downstream policy/approval controls.

---

## 7. Classification Node Input and Output

**Input:** `state: SupportState` (never mutated in place).

**Normal Success Output (partial state update):**
```python
{
    "intent": "order_status",
    "confidence": 0.96,
    "order_id": "ORD-1001",
    "escalate": False,
}
```
If a transient error occurred on attempt 1 and succeeded on retry attempt 2, `"retries": state["retries"] + 1` is also included.

**Protected Fields Untouched:** `messages`, `refund_amount`, and `approval_status` are never modified by `classify_intent`.

---

## 8. Error Handling

| Failure Condition | Retry Attempted? | Returned Partial State Update |
|---|---|---|
| Empty / whitespace customer query | No | `{"intent": None, "confidence": 0.0, "order_id": None, "escalate": True}` |
| Missing `GOOGLE_API_KEY` | No | `{"intent": None, "confidence": 0.0, "order_id": None, "escalate": True}` |
| Invalid model configuration (`404`) or auth error | No | `{"intent": None, "confidence": 0.0, "order_id": None, "escalate": True}` |
| Malformed output, invalid intent, or out-of-range confidence | No | `{"intent": None, "confidence": 0.0, "order_id": None, "escalate": True}` |
| Network failure, API timeout, or rate-limit/quota (`429`) | Yes (1 bounded retry) | `{"intent": None, "confidence": 0.0, "order_id": None, "escalate": True, "retries": prev + 1}` |

- `confidence = 0.0` with `intent = None` is an explicit **failure sentinel**, not a model-predicted probability.
- Failed live API requests **never** silently fall back to offline mock classification or switch providers.

---

## 9. Offline Testing Mechanism

`classifier.py` supports two explicit offline testing paths without touching live Gemini quota:

1. **Dependency Injection (`llm=FakeLLM(...)`)** — Primary method used in `tests/test_classifier.py` to test the real `with_structured_output` + Pydantic validation + escalation pipeline deterministically.
2. **Explicit Offline Mock (`use_offline_mock=True` or `offline_classifier=...`)** — Uses `simulate_offline_classification()`, clearly marked `[SIMULATED OFFLINE MOCK]` with simple keyword matching for repeatable offline demos. It is never invoked unless explicitly requested by the caller.

---

## 10. Actual Live Classification Results (`gemini-3.5-flash-lite`)

Executed directly against the live Gemini API using `classify_intent(create_initial_state(query))`:

| Customer Query | Expected Intent | Actual Intent | Actual Confidence | Actual `order_id` | Escalate | Next Route (`determine_next_route`) |
|---|---|---|---|---|---|---|
| `Where is my order ORD-1001?` | `order_status` | `order_status` | `0.96` | `ORD-1001` | `False` | `order_status` |
| `I want my money back for ORD-1004.` | `refund` | `refund` | `0.95` | `ORD-1004` | `False` | `refund_policy` |
| `Does this laptop have a warranty?` | `product_question` | `product_question` | `0.95` | `None` | `False` | `product_rag` |
| `I want to speak to a human about your terrible service.` | `complaint` | `complaint` | `0.98` | `None` | `True` | `escalate_human` |
| `Hello, what can you help me with?` | `other` | `other` | `0.95` | `None` | `False` | `other_help_menu` |
| `Something is wrong.` | Ambiguous (inspect confidence) | `other` | `0.40` | `None` | `True` | `escalate_human` |

No discrepancies occurred across the 6 test queries; no post-hoc prompt tuning was needed.

---

## 11. Limitations of LLM-Generated Confidence

- The `confidence` field returned by Gemini is a **self-reported score**, not a statistically calibrated probability (e.g., a score of `0.95` does not mathematically guarantee 95% accuracy on unseen traffic).
- LLMs can occasionally be overconfident on subtle edge cases or adversarial inputs.
- For this reason, ShopKart never relies on confidence alone for financial safety: deterministic business rules (`confidence < 0.7`, mandatory `complaint` escalation, and downstream `refund_amount > INR 2,000` human approval in later phases) remain strictly enforced in Python code outside the LLM.
