"""Central configuration constants for the ShopKart customer support system.

Preserves all original Case Study 33 business rules, traffic assumptions,
and token pricing parameters in a single module.
"""

from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from a local .env file if one exists.
load_dotenv()

# Project paths
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
ORDERS_FILE: Path = DATA_DIR / "orders.json"
PRODUCTS_FILE: Path = DATA_DIR / "products.json"
REFUND_POLICY_FILE: Path = DATA_DIR / "refund_policy.json"
APP_DB_PATH: Path = DATA_DIR / "shopkart.db"
CHECKPOINT_DB_PATH: Path = DATA_DIR / "shopkart_checkpoints.db"
# Explicitly designated demonstration databases eligible for UI demo reset
DEMO_APP_DB_PATH: Path = DATA_DIR / "shopkart_demo.db"
DEMO_CHECKPOINT_DB_PATH: Path = DATA_DIR / "shopkart_demo_checkpoints.db"

# Original Case Study 33 operational thresholds and volume
DAILY_CHAT_VOLUME: int = 10_000
CONFIDENCE_THRESHOLD: float = 0.7
REFUND_APPROVAL_THRESHOLD_INR: float = 2000.0

# Traffic distribution assumptions (in percentages)
LOW_CONFIDENCE_TRAFFIC_PERCENT: float = 8.0

# Intent distribution among remaining confident chats (must total 100%)
INTENT_DISTRIBUTION_PERCENT: dict[str, float] = {
    "order_status": 45.0,
    "refund": 25.0,
    "product_question": 15.0,
    "complaint": 10.0,
    "other": 5.0,
}

# Refund category split by amount threshold (must total 100%)
REFUND_AMOUNT_DISTRIBUTION_PERCENT: dict[str, float] = {
    "auto_eligible": 70.0,  # Up to and including INR 2,000
    "human_approval_required": 30.0,  # Above INR 2,000
}

# Token pricing assumptions (INR per 1 million tokens)
INPUT_TOKEN_PRICE_PER_MILLION_INR: float = 40.0
OUTPUT_TOKEN_PRICE_PER_MILLION_INR: float = 120.0

# Average token usage per routing path (from Case Study 33)
TOKEN_ASSUMPTIONS_PER_PATH: dict[str, dict[str, int]] = {
    "order_status": {"input_tokens": 1800, "output_tokens": 180},
    "refund": {"input_tokens": 4000, "output_tokens": 400},
    "product_question": {"input_tokens": 3100, "output_tokens": 280},
    "human_handoff": {"input_tokens": 1500, "output_tokens": 230},
    "other": {"input_tokens": 900, "output_tokens": 120},
}

# Gemini LLM configuration (Phase 2)
# Verified against the project's live Gemini API model catalog and quota.
GEMINI_MODEL_NAME: str = "gemini-3.5-flash-lite"
# Low temperature is applied for models that accept custom sampling parameters;
# fixed-sampling models (such as gemini-3.5-flash-lite) omit it cleanly.
GEMINI_TEMPERATURE: float = 0.0
GEMINI_REQUEST_TIMEOUT_SECONDS: float = 20.0
GEMINI_MAX_RETRIES: int = 1

