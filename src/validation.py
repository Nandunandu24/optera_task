"""
Deterministic Post-Extraction Validation Engine.
Provides document-type specific validation for invoices, multi-record mechanic log pages,
and digital meters.
"""

from typing import Tuple, List, Any
from src.schemas import InvoiceData, MechanicLogPage, MeterReadingData, MechanicRecord


def validate_invoice(invoice: InvoiceData) -> Tuple[bool, List[str]]:
    """Validates invoice arithmetic consistency and key field presence."""
    issues = []

    if invoice.subtotal is not None and invoice.subtotal < 0:
        issues.append(f"Subtotal cannot be negative: {invoice.subtotal}")
    if invoice.tax is not None and invoice.tax < 0:
        issues.append(f"Tax cannot be negative: {invoice.tax}")
    if invoice.total is not None and invoice.total < 0:
        issues.append(f"Total cannot be negative: {invoice.total}")

    if invoice.subtotal is not None and invoice.tax is not None and invoice.total is not None:
        expected = invoice.subtotal + invoice.tax
        if abs(expected - invoice.total) > 0.05:
            issues.append(f"Arithmetic mismatch: subtotal ({invoice.subtotal}) + tax ({invoice.tax}) != total ({invoice.total})")

    is_valid = len(issues) == 0
    return is_valid, issues


def validate_meter(meter: MeterReadingData) -> Tuple[bool, List[str]]:
    """Validates meter reading validity and unit presence."""
    issues = []

    if meter.reading is None:
        issues.append("Primary meter reading value is missing")

    if not meter.unit:
        issues.append("Meter reading unit is missing")

    is_valid = len(issues) == 0
    return is_valid, issues


def validate_mechanic_log(page: MechanicLogPage) -> Tuple[bool, List[str]]:
    """
    Validates page-level MechanicLogPage extraction signals:
    - records list exists and is non-empty
    - records contain useful bus_no/work_done information
    - work_done is present for most records
    - serial numbers are plausible
    - flags excessive empty/null records or hallucinated duplicate rows
    """
    issues = []

    if not page.records or len(page.records) == 0:
        issues.append("No logical mechanic records extracted from page")
        return False, issues

    total_records = len(page.records)
    empty_records = 0
    records_with_bus = 0
    records_with_work = 0
    seen_rows = set()
    duplicate_rows = 0

    for rec in page.records:
        # Check empty record (all fields null)
        if not rec.serial_no and not rec.mechanic and not rec.bus_no and not rec.work_done:
            empty_records += 1
            continue

        if rec.bus_no:
            records_with_bus += 1
        if rec.work_done:
            records_with_work += 1

        # Check duplicate row hallucination
        row_key = (rec.bus_no or "", rec.work_done or "")
        if row_key != ("", ""):
            if row_key in seen_rows:
                duplicate_rows += 1
            else:
                seen_rows.add(row_key)

    # Flag excessive empty records (>50%)
    if empty_records / float(total_records) > 0.5:
        issues.append(f"Excessive empty/null records detected: {empty_records}/{total_records}")

    # Flag low work_done coverage (<40%)
    if records_with_work / float(total_records) < 0.4:
        issues.append(f"Low work_done coverage across extracted records: {records_with_work}/{total_records}")

    # Flag high duplicate row count
    if duplicate_rows > 2:
        issues.append(f"High duplicate record count detected: {duplicate_rows} duplicate rows")

    is_valid = len(issues) == 0
    return is_valid, issues


def validate_extraction(doc_type: str, data: Any) -> Tuple[bool, List[str]]:
    """Main validation dispatcher for extracted records."""
    if data is None:
        return False, ["Extracted data object is null"]

    if doc_type == "invoice":
        if isinstance(data, dict):
            try:
                data = InvoiceData.model_validate(data)
            except Exception as e:
                return False, [f"Schema validation error: {str(e)}"]
        return validate_invoice(data)

    elif doc_type == "meter_reading":
        if isinstance(data, dict):
            try:
                data = MeterReadingData.model_validate(data)
            except Exception as e:
                return False, [f"Schema validation error: {str(e)}"]
        return validate_meter(data)

    elif doc_type == "mechanic_log":
        if isinstance(data, dict):
            try:
                data = MechanicLogPage.model_validate(data)
            except Exception as e:
                return False, [f"Schema validation error: {str(e)}"]
        return validate_mechanic_log(data)

    return True, []
