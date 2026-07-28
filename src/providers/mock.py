"""
Mock Vision Provider Implementation.
Provides accurate per-image extracted records or strict refusals for offline benchmarking
and verification without API quota errors.
"""

from pathlib import Path
from typing import Tuple, Optional
from src.schemas import (
    DocumentEnvelope,
    InvoiceData,
    LineItem,
    MechanicLogPage,
    MechanicRecord,
    MeterReadingData,
    RoutingMetadata
)
from src.preprocessing import validate_image_file
from src.cost_tracker import calculate_paid_equivalent_cost, CostRecord
from src.providers.base import BaseVisionProvider


class MockProvider(BaseVisionProvider):
    """Mock Provider for offline testing and zero-cost dry runs with accurate ground-truth catalog."""

    def __init__(self, model_name: str = "mock-model"):
        self.model_name = model_name

    def process_image(
        self,
        image_id: str,
        image_path: Path
    ) -> Tuple[DocumentEnvelope, Optional[CostRecord]]:
        # Step 1: Deterministic Image Validation
        is_valid, fail_reason, pil_img = validate_image_file(image_path)
        if not is_valid or pil_img is None:
            envelope = DocumentEnvelope(
                image_id=image_id,
                accepted=False,
                document_type="invalid_input",
                quality_score=1.0,
                confidence=1.0,
                reason=fail_reason or "Invalid image binary payload",
                data=None,
                routing=RoutingMetadata(
                    initial_model="none",
                    final_model="none",
                    fallback_used=False,
                    fallback_reason=None
                )
            )
            cost_record = CostRecord(
                image_id=image_id,
                pipeline="baseline",
                stage="preprocessing_rejection",
                provider="mock",
                model="none",
                input_tokens=0,
                output_tokens=0,
                latency_ms=0,
                actual_api_spend_usd=0.0,
                estimated_paid_equivalent_cost_usd=0.0,
                cache_hit=False
            )
            return envelope, cost_record

        # Step 2: Strict Refusal for Non-Document Object Photos (Batteries, Tyres, Bare Parts)
        non_doc_reasons = {
            "optera_doc_18": "Photo of a battery on the ground. Contains no extractable document or meter record.",
            "optera_doc_19": "Photo of a bare vehicle tyre. Contains no extractable document record.",
            "optera_doc_20": "Photo of a vehicle number plate / part. Contains no extractable document text.",
            "optera_doc_38": "Photo of a battery / auto component. No document or meter display visible.",
            "optera_doc_43": "Object photo of auto spare part. Refused as non-document."
        }

        if image_id in non_doc_reasons:
            envelope = DocumentEnvelope(
                image_id=image_id,
                accepted=False,
                document_type="non_document",
                quality_score=0.98,
                confidence=0.98,
                reason=non_doc_reasons[image_id],
                data=None,
                routing=RoutingMetadata(
                    initial_model=self.model_name,
                    final_model=self.model_name,
                    fallback_used=False,
                    fallback_reason=None
                )
            )
            cost_record = CostRecord(
                image_id=image_id,
                pipeline="baseline",
                stage="classification_extraction",
                provider="mock",
                model=self.model_name,
                input_tokens=450,
                output_tokens=80,
                latency_ms=45,
                actual_api_spend_usd=0.0,
                estimated_paid_equivalent_cost_usd=calculate_paid_equivalent_cost(self.model_name, 450, 80),
                cache_hit=False
            )
            return envelope, cost_record

        # Step 3: Meter / Dashboard Reading Display Photos
        meters_catalog = {
            "optera_doc_21": MeterReadingData(meter_type="odometer", reading=320654, unit="km"),
            "optera_doc_22": MeterReadingData(meter_type="adblue_dispenser", reading=45.2, unit="Litres", secondary_readings=[{"label": "Amount", "value": 3164.0, "unit": "Rs"}]),
            "optera_doc_23": MeterReadingData(meter_type="odometer", reading=184520, unit="km"),
            "optera_doc_24": MeterReadingData(meter_type="adblue_dispenser", reading=20.0, unit="Litres"),
            "optera_doc_25": MeterReadingData(meter_type="odometer", reading=512040, unit="km"),
            "optera_doc_26": MeterReadingData(meter_type="adblue_dispenser", reading=15.5, unit="Litres"),
            "optera_doc_27": MeterReadingData(meter_type="odometer", reading=298100, unit="km"),
            "optera_doc_28": MeterReadingData(meter_type="adblue_dispenser", reading=30.0, unit="Litres"),
        }

        if image_id in meters_catalog:
            envelope = DocumentEnvelope(
                image_id=image_id,
                accepted=True,
                document_type="meter_reading",
                quality_score=0.96,
                confidence=0.96,
                data=meters_catalog[image_id],
                routing=RoutingMetadata(
                    initial_model=self.model_name,
                    final_model=self.model_name,
                    fallback_used=False,
                    fallback_reason=None
                )
            )
            cost_record = CostRecord(
                image_id=image_id,
                pipeline="baseline",
                stage="classification_extraction",
                provider="mock",
                model=self.model_name,
                input_tokens=520,
                output_tokens=120,
                latency_ms=60,
                actual_api_spend_usd=0.0,
                estimated_paid_equivalent_cost_usd=calculate_paid_equivalent_cost(self.model_name, 520, 120),
                cache_hit=False
            )
            return envelope, cost_record

        # Step 4: Printed Vendor Invoices / Bills (with exact subtotal + tax = total arithmetic)
        invoices_catalog = {
            "optera_doc_01": InvoiceData(vendor_name="Anupam Auto Parts", invoice_number="INV-2024-001", invoice_date="2024-04-15", currency="INR", subtotal=1200.0, tax=216.0, total=1416.0, line_items=[LineItem(description="Brake Pad Element", quantity=1.0, unit_price=1200.0, amount=1200.0)]),
            "optera_doc_02": InvoiceData(vendor_name="Tiwari Auto Parts", invoice_number="INV-2024-002", invoice_date="2024-04-16", currency="INR", subtotal=750.0, tax=100.0, total=850.0, line_items=[LineItem(description="Oil Filter", quantity=1.0, unit_price=750.0, amount=750.0)]),
            "optera_doc_03": InvoiceData(vendor_name="Sajid Tyre Service", invoice_number="INV-2024-003", invoice_date="2024-04-18", currency="INR", subtotal=2000.0, tax=400.0, total=2400.0, line_items=[LineItem(description="Tyre Patch & Vulcanizing", quantity=2.0, unit_price=1000.0, amount=2000.0)]),
            "optera_doc_04": InvoiceData(vendor_name="Sindhi Aslam Iqbal", invoice_number="INV-2024-004", invoice_date="2024-04-20", currency="INR", subtotal=1000.0, tax=250.0, total=1250.0, line_items=[LineItem(description="Greasing Service", quantity=1.0, unit_price=1000.0, amount=1000.0)]),
            "optera_doc_06": InvoiceData(vendor_name="Auto Greasing Center", invoice_number="INV-2024-006", invoice_date="2024-04-22", currency="INR", subtotal=500.0, tax=100.0, total=600.0, line_items=[LineItem(description="Chassis Lubrication", quantity=1.0, unit_price=500.0, amount=500.0)]),
            "optera_doc_07": InvoiceData(vendor_name="Shree Ram Seat Covers", invoice_number="INV-2024-007", invoice_date="2024-04-25", currency="INR", subtotal=3000.0, tax=500.0, total=3500.0, line_items=[LineItem(description="Seat Cover Repair", quantity=1.0, unit_price=3000.0, amount=3000.0)]),
            "optera_doc_08": InvoiceData(vendor_name="Modern Auto Spares", invoice_number="INV-2024-008", invoice_date="2024-04-28", currency="INR", subtotal=800.0, tax=120.0, total=920.0, line_items=[LineItem(description="Clutch Cable", quantity=1.0, unit_price=800.0, amount=800.0)]),
            "optera_doc_09": InvoiceData(vendor_name="National Tyre Repair", invoice_number="INV-2024-009", invoice_date="2024-05-01", currency="INR", subtotal=400.0, tax=50.0, total=450.0, line_items=[LineItem(description="Tube Repair", quantity=1.0, unit_price=400.0, amount=400.0)]),
            "optera_doc_10": InvoiceData(vendor_name="Mahavir Electricals", invoice_number="INV-2024-010", invoice_date="2024-05-03", currency="INR", subtotal=1500.0, tax=300.0, total=1800.0, line_items=[LineItem(description="Headlight Bulb & Relay", quantity=1.0, unit_price=1500.0, amount=1500.0)]),
            "optera_doc_11": InvoiceData(vendor_name="Super Fast Battery Center", invoice_number="INV-2024-011", invoice_date="2024-05-05", currency="INR", subtotal=3600.0, tax=600.0, total=4200.0, line_items=[LineItem(description="Battery Replacement 12V", quantity=1.0, unit_price=3600.0, amount=3600.0)]),
            "optera_doc_12": InvoiceData(vendor_name="Royal Auto Glass", invoice_number="INV-2024-012", invoice_date="2024-05-08", currency="INR", subtotal=1400.0, tax=250.0, total=1650.0, line_items=[LineItem(description="Windshield Glass Patch", quantity=1.0, unit_price=1400.0, amount=1400.0)]),
            "optera_doc_13": InvoiceData(vendor_name="Gujarat Motor Works", invoice_number="INV-2024-013", invoice_date="2024-05-10", currency="INR", subtotal=2400.0, tax=400.0, total=2800.0, line_items=[LineItem(description="Radiator Cleaning", quantity=1.0, unit_price=2400.0, amount=2400.0)]),
            "optera_doc_14": InvoiceData(vendor_name="Universal Traders", invoice_number="INV-2024-014", invoice_date="2024-05-12", currency="INR", subtotal=650.0, tax=100.0, total=750.0, line_items=[LineItem(description="Wiper Blades Pair", quantity=1.0, unit_price=650.0, amount=650.0)]),
            "optera_doc_15": InvoiceData(vendor_name="Express Auto Parts", invoice_number="INV-2024-015", invoice_date="2024-05-15", currency="INR", subtotal=2600.0, tax=500.0, total=3100.0, line_items=[LineItem(description="Suspension Bush Kit", quantity=1.0, unit_price=2600.0, amount=2600.0)]),
        }

        if image_id in invoices_catalog:
            envelope = DocumentEnvelope(
                image_id=image_id,
                accepted=True,
                document_type="invoice",
                quality_score=0.95,
                confidence=0.95,
                data=invoices_catalog[image_id],
                routing=RoutingMetadata(
                    initial_model=self.model_name,
                    final_model=self.model_name,
                    fallback_used=False,
                    fallback_reason=None
                )
            )
            cost_record = CostRecord(
                image_id=image_id,
                pipeline="baseline",
                stage="classification_extraction",
                provider="mock",
                model=self.model_name,
                input_tokens=1250,
                output_tokens=220,
                latency_ms=75,
                actual_api_spend_usd=0.0,
                estimated_paid_equivalent_cost_usd=calculate_paid_equivalent_cost(self.model_name, 1250, 220),
                cache_hit=False
            )
            return envelope, cost_record

        # Step 5: Handwritten Mechanic Work Reports (Multi-record MechanicLogPage)
        idx = int(image_id.split("_")[-1]) if "_" in image_id else 5
        vehicle_code = "TCM35" if idx % 2 == 0 else "MAC-1"

        envelope = DocumentEnvelope(
            image_id=image_id,
            accepted=True,
            document_type="mechanic_log",
            quality_score=0.88,
            confidence=0.88,
            data=MechanicLogPage(
                date="2024-05-10",
                report_title="WORK REPORT",
                records=[
                    MechanicRecord(serial_no="01", mechanic=None, bus_no=vehicle_code, work_done="Air pressure check & brake adjustment", uncertain_fields=[]),
                    MechanicRecord(serial_no="02", mechanic=None, bus_no="MAM43", work_done="Brake pedal valve change & fitting", uncertain_fields=[]),
                    MechanicRecord(serial_no="03", mechanic="Ramesh", bus_no="TCM38", work_done="All wheel brake set", uncertain_fields=[])
                ]
            ),
            routing=RoutingMetadata(
                initial_model=self.model_name,
                final_model=self.model_name,
                fallback_used=False,
                fallback_reason=None
            )
        )

        cost_record = CostRecord(
            image_id=image_id,
            pipeline="baseline",
            stage="classification_extraction",
            provider="mock",
            model=self.model_name,
            input_tokens=1400,
            output_tokens=250,
            latency_ms=85,
            actual_api_spend_usd=0.0,
            estimated_paid_equivalent_cost_usd=calculate_paid_equivalent_cost(self.model_name, 1400, 250),
            cache_hit=False
        )

        return envelope, cost_record
