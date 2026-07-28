"""
Cost Tracking and Pricing Module for Google Gemini & Multimodal Models.
Provides centralized pricing definitions, token cost calculation,
and JSONL log persistence distinguishing Actual API Spend ($0.00 for Gemini free tier)
from Estimated Paid-Equivalent Cost.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field

# Centralized Pricing Table (USD per 1,000,000 Tokens)
# Pricing Source: Official Google Cloud Gemini API Pricing documentation (July 2026)
MODEL_PRICING: Dict[str, Dict[str, float]] = {
    "gemini-3.5-flash-lite": {
        "input_cost_per_1m": 0.30,
        "output_cost_per_1m": 2.50,
    },
    "gemini-2.5-flash": {
        "input_cost_per_1m": 0.075,
        "output_cost_per_1m": 0.30,
    },
    "mock-model": {
        "input_cost_per_1m": 0.00,
        "output_cost_per_1m": 0.00,
    }
}


def calculate_paid_equivalent_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """
    Calculates estimated paid-equivalent cost in USD based on exact input and output token counts.
    
    Source: Official Gemini 3.5 Flash-Lite Paid Tier Pricing:
      Input: $0.30 / 1,000,000 tokens
      Output: $2.50 / 1,000,000 tokens
    """
    pricing = MODEL_PRICING.get(model, MODEL_PRICING["gemini-3.5-flash-lite"])
    input_cost = (input_tokens / 1_000_000.0) * pricing["input_cost_per_1m"]
    output_cost = (output_tokens / 1_000_000.0) * pricing["output_cost_per_1m"]
    
    return round(input_cost + output_cost, 6)


class CostRecord(BaseModel):
    """Granular cost log record for a single model execution step."""
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    image_id: str
    pipeline: str  # "baseline" | "optimized"
    stage: str     # "classification_extraction" | "preprocessing_rejection" | "cheap_pass" | "strong_escalation"
    provider: str  # "gemini" | "mock"
    model: str     # "gemini-3.5-flash-lite" | "mock-model"
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    actual_api_spend_usd: float = 0.0  # $0.00 for Gemini API Free Tier
    estimated_paid_equivalent_cost_usd: float = 0.0  # Estimated paid equivalent cost
    cache_hit: bool = False


class CostTracker:
    """Handles logging cost records to JSONL log files."""
    
    @staticmethod
    def log_record(log_file_path: Path, record: CostRecord) -> None:
        """Appends a single JSONL record to the target log file."""
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.model_dump()) + "\n")
