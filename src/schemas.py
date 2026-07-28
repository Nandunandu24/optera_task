"""
Pydantic schemas for the Optera Document Extraction Pipeline.
Defines canonical schemas for invoices, multi-record mechanic work report pages,
meter readings, refusals, and the common envelope wrapping every result.
"""

from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field, field_validator


class LineItem(BaseModel):
    """Line item for vendor invoices/bills."""
    description: Optional[str] = Field(default=None, description="Description of item or service")
    quantity: Optional[float] = Field(default=None, description="Quantity purchased")
    unit_price: Optional[float] = Field(default=None, description="Price per unit")
    amount: Optional[float] = Field(default=None, description="Total amount for this line item")


class InvoiceData(BaseModel):
    """Schema for printed or handwritten vendor bills / invoices."""
    vendor_name: Optional[str] = Field(default=None, description="Name of the issuing vendor/shop")
    invoice_number: Optional[str] = Field(default=None, description="Invoice or bill number")
    invoice_date: Optional[str] = Field(default=None, description="Date of the invoice (YYYY-MM-DD or raw string)")
    currency: Optional[str] = Field(default=None, description="Currency symbol or code (e.g. INR, USD, Rs)")
    subtotal: Optional[float] = Field(default=None, description="Subtotal before taxes")
    tax: Optional[float] = Field(default=None, description="Total tax or GST amount")
    total: Optional[float] = Field(default=None, description="Final total bill amount")
    line_items: List[LineItem] = Field(default_factory=list, description="List of purchased items")


class MechanicRecord(BaseModel):
    """Logical maintenance record corresponding to a row/job in a handwritten work report."""
    serial_no: Optional[Union[str, int]] = Field(default=None, description="Row serial number (e.g. 01, 02, 1)")
    mechanic: Optional[str] = Field(default=None, description="Mechanic name if associated or visually grouped")
    bus_no: Optional[str] = Field(default=None, description="Raw bus or vehicle code (e.g. TCM17, MAM43, MAC-1)")
    work_done: Optional[str] = Field(default=None, description="Work or service description (combined if multi-line)")
    uncertain_fields: List[str] = Field(default_factory=list, description="List of field names that were unreadable")

    @field_validator('serial_no', mode='before')
    def coerce_serial_no(cls, v):
        if v is not None:
            return str(v)
        return v


class MechanicLogPage(BaseModel):
    """Page-level schema for handwritten mechanic work reports containing multiple logical records."""
    date: Optional[str] = Field(default=None, description="Page-level date (YYYY-MM-DD or raw string)")
    report_title: Optional[str] = Field(default=None, description="Report or page heading (e.g. WORK REPORT)")
    records: List[MechanicRecord] = Field(default_factory=list, description="List of logical maintenance records on the page")


class MeterReadingData(BaseModel):
    """Schema for dashboard/meter displays (odometers, dispenser meters)."""
    meter_type: Optional[Literal["odometer", "adblue_dispenser", "fuel_pump", "digital_gauge"]] = Field(
        default=None, description="Category of meter"
    )
    reading: Optional[float] = Field(default=None, description="Primary numerical reading value")
    unit: Optional[str] = Field(default=None, description="Unit of measurement (e.g. km, Litres)")
    secondary_readings: Dict[str, Any] = Field(
        default_factory=dict, description="Additional readings visible (e.g. trip meter, totalizer)"
    )


class RoutingMetadata(BaseModel):
    """Metadata tracking cost optimization, model routing, and fallbacks."""
    initial_model: str = Field(..., description="Model ID that attempted initial extraction")
    final_model: str = Field(..., description="Model ID that produced the final extraction")
    fallback_used: bool = Field(default=False, description="True if strong model escalation was triggered")
    fallback_reason: Optional[str] = Field(default=None, description="Reason for escalation if applicable")


class DocumentEnvelope(BaseModel):
    """
    Standard top-level JSON container for all output images.
    Mandated by project design to distinguish accepted documents from refusals.
    """
    image_id: str = Field(..., description="Unique filename or image ID (e.g. optera_doc_01)")
    accepted: bool = Field(..., description="True if valid document/meter image, False if object/invalid")
    document_type: Literal["invoice", "mechanic_log", "meter_reading", "non_document", "invalid_input", "unknown"] = Field(
        ..., description="Detected category of the input image"
    )
    quality_score: float = Field(..., description="Rule-based heuristic quality score between 0.0 and 1.0")
    confidence: float = Field(..., description="Confidence score corresponding to quality_score")
    reason: Optional[str] = Field(default=None, description="Refusal or validation message")
    data: Optional[Union[InvoiceData, MechanicLogPage, MeterReadingData, Dict[str, Any]]] = Field(
        default=None, description="Structured payload if accepted, null if refused"
    )
    routing: RoutingMetadata = Field(..., description="Routing and cost tracking metadata")
