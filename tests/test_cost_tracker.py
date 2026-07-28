"""
Unit tests for cost tracking and calculation module.
"""

import json
from pathlib import Path
import pytest
from src.cost_tracker import calculate_paid_equivalent_cost, CostRecord, CostTracker, MODEL_PRICING


def test_calculate_cost_gemini():
    # gemini-3.5-flash-lite: $0.30 / 1M input, $2.50 / 1M output
    # 1,000,000 input tokens = $0.30
    # 1,000,000 output tokens = $2.50
    # Total = $2.80
    cost = calculate_paid_equivalent_cost("gemini-3.5-flash-lite", input_tokens=1_000_000, output_tokens=1_000_000)
    assert pytest.approx(cost, rel=1e-5) == 2.80


def test_calculate_cost_zero_tokens():
    cost = calculate_paid_equivalent_cost("gemini-3.5-flash-lite", input_tokens=0, output_tokens=0)
    assert cost == 0.0


def test_cost_tracker_log_record(tmp_path: Path):
    log_file = tmp_path / "logs" / "test_costs.jsonl"
    record = CostRecord(
        image_id="optera_doc_01",
        pipeline="baseline",
        stage="classification_extraction",
        provider="gemini",
        model="gemini-3.5-flash-lite",
        input_tokens=1200,
        output_tokens=300,
        latency_ms=1150,
        actual_api_spend_usd=0.0,
        estimated_paid_equivalent_cost_usd=0.00111,
        cache_hit=False
    )

    CostTracker.log_record(log_file, record)

    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1

    parsed = json.loads(lines[0])
    assert parsed["image_id"] == "optera_doc_01"
    assert parsed["model"] == "gemini-3.5-flash-lite"
    assert parsed["actual_api_spend_usd"] == 0.0
    assert parsed["estimated_paid_equivalent_cost_usd"] == 0.00111
