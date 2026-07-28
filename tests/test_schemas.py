"""
Unit tests for updated Pydantic schemas.
Verifies MechanicLogPage, MechanicRecord, InvoiceData, and DocumentEnvelope.
"""

import pytest
from src.schemas import (
    InvoiceData,
    LineItem,
    MechanicLogPage,
    MechanicRecord,
    MeterReadingData,
    DocumentEnvelope,
    RoutingMetadata
)


def test_invoice_schema_valid():
    invoice = InvoiceData(
        vendor_name="Anupam Auto Parts",
        invoice_number="INV-2024-001",
        invoice_date="2024-05-12",
        currency="INR",
        subtotal=1500.0,
        tax=270.0,
        total=1770.0,
        line_items=[
            LineItem(description="Brake Shoe", quantity=2, unit_price=750.0, amount=1500.0)
        ]
    )
    assert invoice.vendor_name == "Anupam Auto Parts"
    assert invoice.total == 1770.0


def test_mechanic_log_page_schema():
    page = MechanicLogPage(
        date="2024-06-01",
        report_title="WORK REPORT",
        records=[
            MechanicRecord(
                serial_no="01",
                mechanic=None,
                bus_no="TCM17",
                work_done="Air pressure check",
                uncertain_fields=[]
            ),
            MechanicRecord(
                serial_no="02",
                mechanic="Ramesh",
                bus_no="MAM43",
                work_done=None,
                uncertain_fields=["work_done"]
            )
        ]
    )
    assert page.report_title == "WORK REPORT"
    assert len(page.records) == 2
    assert page.records[0].bus_no == "TCM17"
    assert page.records[1].uncertain_fields == ["work_done"]


def test_document_envelope_quality_score():
    envelope = DocumentEnvelope(
        image_id="optera_doc_05",
        accepted=True,
        document_type="mechanic_log",
        quality_score=0.85,
        confidence=0.85,
        reason=None,
        data=MechanicLogPage(
            date="2024-05-10",
            report_title="WORK REPORT",
            records=[MechanicRecord(serial_no="01", bus_no="TCM35", work_done="Brake pad change")]
        ),
        routing=RoutingMetadata(
            initial_model="gpt-4o-mini",
            final_model="gpt-4o-mini",
            fallback_used=False,
            fallback_reason=None
        )
    )
    dumped = envelope.model_dump()
    assert dumped["quality_score"] == 0.85
    assert dumped["routing"]["initial_model"] == "gpt-4o-mini"
    assert dumped["routing"]["fallback_used"] is False
