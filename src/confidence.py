"""
Heuristic Quality Score & Confidence Module.
Computes document-type specific quality_score combining schema validity,
record completeness, field completeness, validation checks, and uncertainty penalties.
"""

from typing import Any, Dict, Optional
from src.validation import validate_extraction, validate_mechanic_log
from src.schemas import InvoiceData, MechanicLogPage, MeterReadingData


def compute_mechanic_log_quality(page: MechanicLogPage) -> float:
    """
    Computes document-type specific quality_score for MechanicLogPage:
    quality_score = schema_score + record_completeness_score + field_completeness_score + validation_score - uncertainty_penalty
    """
    if not page or not page.records:
        return 0.0

    total_records = len(page.records)
    if total_records == 0:
        return 0.0

    # 1. Schema score (0.20)
    schema_score = 0.20

    # 2. Record completeness score (0.35 max)
    valid_records = sum(1 for r in page.records if r.bus_no or r.work_done)
    rec_completeness = (valid_records / float(total_records)) * 0.35

    # 3. Field completeness score (0.25 max)
    complete_records = sum(1 for r in page.records if r.bus_no and r.work_done)
    field_completeness = (complete_records / float(total_records)) * 0.25

    # 4. Validation score (0.20 max)
    is_valid, _ = validate_mechanic_log(page)
    validation_score = 0.20 if is_valid else 0.0

    # 5. Uncertainty penalty (0.05 per uncertain field)
    total_uncertain = sum(len(r.uncertain_fields) for r in page.records if r.uncertain_fields)
    uncertainty_penalty = min(0.30, total_uncertain * 0.05)

    score = schema_score + rec_completeness + field_completeness + validation_score - uncertainty_penalty
    return round(max(0.0, min(1.0, score)), 4)


def calculate_quality_score(
    doc_type: str,
    data: Any,
    class_certainty: float = 0.9,
    w_class: float = 0.3,
    w_comp: float = 0.4,
    w_valid: float = 0.3
) -> float:
    """
    Main quality score dispatcher.
    Returns heuristic quality_score bounded between 0.0 and 1.0.
    """
    if doc_type in ("non_document", "invalid_input"):
        return 1.0  # Refusals do not suffer quality degradation

    if doc_type == "mechanic_log":
        if isinstance(data, dict):
            try:
                data = MechanicLogPage.model_validate(data)
            except Exception:
                return 0.20
        return compute_mechanic_log_quality(data)

    elif doc_type == "invoice":
        if isinstance(data, dict):
            try:
                data = InvoiceData.model_validate(data)
            except Exception:
                return 0.20

        is_valid, _ = validate_extraction(doc_type, data)
        v_valid = 1.0 if is_valid else 0.0
        has_items = 1.0 if data.line_items else 0.5
        has_total = 1.0 if data.total is not None else 0.0

        f_comp = has_total * 0.6 + has_items * 0.4
        score = (w_class * class_certainty) + (w_comp * f_comp) + (w_valid * v_valid)
        return round(max(0.0, min(1.0, score)), 4)

    elif doc_type == "meter_reading":
        if isinstance(data, dict):
            try:
                data = MeterReadingData.model_validate(data)
            except Exception:
                return 0.20
        has_reading = 1.0 if data.reading is not None else 0.0
        has_unit = 1.0 if data.unit else 0.0
        return round((has_reading * 0.6 + has_unit * 0.4), 4)

    return 0.5


def should_escalate(quality_score: float, threshold: float = 0.75) -> bool:
    """Returns True if quality_score falls below the configurable escalation threshold."""
    return quality_score < threshold
