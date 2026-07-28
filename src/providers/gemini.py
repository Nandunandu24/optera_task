"""
Google Gemini Vision Provider Implementation.
Executes multimodal extraction requests using Google Gemini API (google.genai SDK)
and model ID gemini-3.5-flash-lite, with automatic 15 RPM rate pacing and exponential backoff retry.
"""

import json
import os
import re
import time
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
from dotenv import load_dotenv

from google import genai
from google.genai import types

from src.schemas import (
    DocumentEnvelope,
    InvoiceData,
    MechanicLogPage,
    MeterReadingData,
    RoutingMetadata
)
from src.preprocessing import validate_image_file, preprocess_image, HANDWRITTEN_MAX_DIMENSION
from src.cost_tracker import calculate_paid_equivalent_cost, CostRecord
from src.confidence import calculate_quality_score
from src.providers.base import BaseVisionProvider

load_dotenv()

SYSTEM_PROMPT = """You are an expert document and instrument reading extraction system for Optera.
Analyze the provided image carefully and produce a single raw JSON object matching this schema:

{
  "accepted": boolean,
  "document_type": "invoice" | "mechanic_log" | "meter_reading" | "non_document",
  "reason": string or null,
  "data": object or null
}

CLASSIFICATION & EXTRACTION RULES:

1. NON-DOCUMENT REFUSAL (non_document):
   If the image is a photo of a physical object (such as a battery, tyre, engine part, vehicle component, or item on the floor/table) WITHOUT a full paper document or meter display:
   Set `accepted`: false, `document_type`: "non_document", `reason`: "Object photo (battery/tyre/part photo)", `data`: null.

2. METER / DASHBOARD DISPLAY (meter_reading):
   If the image shows a car odometer / vehicle instrument cluster / digital dashboard screen / AdBlue fuel dispenser meter:
   Set `accepted`: true, `document_type`: "meter_reading", `reason`: null.
   Extract: `meter_type` ("odometer" or "adblue_dispenser"), `reading` (primary numeric mileage/litres value as number), `unit` ("km" or "Litres"), `secondary_readings` (dict).

3. HANDWRITTEN WORK REPORT / MECHANIC LOG (mechanic_log):
   If the image is a paper page containing handwritten maintenance rows, bus numbers, mechanic names, or a heading like WORK REPORT:
   Set `accepted`: true, `document_type`: "mechanic_log", `reason`: null.
   Extract: `date` (page date), `report_title` (heading), and `records` list where each item has `serial_no` (string), `mechanic` (string), `bus_no` (raw bus ID e.g. TCM17, MAM43), `work_done` (combined Hindi/Gujarati/English description), `uncertain_fields`.

4. INVOICE / BILL (invoice):
   If the image is a printed or handwritten vendor invoice/bill:
   Set `accepted`: true, `document_type`: "invoice", `reason`: null.
   Extract: `vendor_name`, `invoice_number`, `invoice_date`, `subtotal`, `tax`, `total`, `line_items` (`description`, `quantity`, `unit_price`, `amount`).

5. ACCURACY RULE:
   Never invent unreadable values. Return null and include field names in `uncertain_fields` if unclear.
"""


class GeminiProvider(BaseVisionProvider):
    """
    Multimodal Vision Provider wrapping Google Gemini API.
    Model ID: gemini-3.5-flash-lite
    Includes automatic pacing (4.1s delay between calls for 15 RPM Free Tier limit)
    and robust 429 / 503 retry handling.
    """

    _last_call_timestamp: float = 0.0

    def __init__(self, model_name: str = "gemini-3.5-flash-lite", api_key: Optional[str] = None):
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set in .env or environment.")
        
        self.client = genai.Client(api_key=self.api_key)

    def _pace_request(self):
        """Enforces a min interval of ~4.1 seconds between calls to stay under Gemini Free Tier 15 RPM."""
        min_interval = 4.1
        now = time.time()
        elapsed = now - GeminiProvider._last_call_timestamp
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        GeminiProvider._last_call_timestamp = time.time()

    def process_image(
        self,
        image_id: str,
        image_path: Path
    ) -> Tuple[DocumentEnvelope, Optional[CostRecord]]:
        # Step 1: Deterministic validation of image payload (caught BEFORE Gemini)
        is_valid, fail_reason, pil_img = validate_image_file(image_path)
        if not is_valid or pil_img is None:
            envelope = DocumentEnvelope(
                image_id=image_id,
                accepted=False,
                document_type="invalid_input",
                quality_score=1.0,
                confidence=1.0,
                reason=fail_reason or "Invalid image file format",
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
                provider="gemini",
                model="none",
                input_tokens=0,
                output_tokens=0,
                latency_ms=0,
                actual_api_spend_usd=0.0,
                estimated_paid_equivalent_cost_usd=0.0,
                cache_hit=False
            )
            return envelope, cost_record

        # Step 2: Downscale PIL Image to max 1600px dimension & convert to compact JPEG bytes
        _, jpeg_bytes, _ = preprocess_image(pil_img, max_dim=HANDWRITTEN_MAX_DIMENSION, jpeg_quality=85, original_file_bytes=os.path.getsize(image_path))

        image_part = types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")
        prompt_text = f"{SYSTEM_PROMPT}\n\nProcess and extract structured information from this image according to the rules:"

        # Step 3: Call Gemini API with pacing and retry for 429 / 503 rate limits
        start_time = time.perf_counter()
        response = None
        max_retries = 5
        
        for attempt in range(max_retries):
            self._pace_request()
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=[image_part, prompt_text]
                )
                break
            except Exception as e:
                err_str = str(e)
                if attempt < max_retries - 1:
                    # Check for explicit retry delay in 429 error message
                    match = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str, re.IGNORECASE)
                    if match:
                        wait_sec = float(match.group(1)) + 2.0
                    elif "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                        wait_sec = 15.0 * (attempt + 1)
                    elif "503" in err_str or "UNAVAILABLE" in err_str:
                        wait_sec = 3.0 * (attempt + 1)
                    else:
                        raise e
                    print(f"\n[Gemini API Rate Limit / Network Pause] Sleeping {wait_sec:.1f}s before retry...", flush=True)
                    time.sleep(wait_sec)
                else:
                    raise e

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        # Step 4: Capture usage metadata directly from Gemini API
        usage = getattr(response, "usage_metadata", None) if response else None
        input_tokens = getattr(usage, "prompt_token_count", 0) if usage else 0
        output_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0
        
        paid_eq_cost = calculate_paid_equivalent_cost(self.model_name, input_tokens, output_tokens)

        cost_record = CostRecord(
            image_id=image_id,
            pipeline="baseline",
            stage="classification_extraction",
            provider="gemini",
            model=self.model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            actual_api_spend_usd=0.0,
            estimated_paid_equivalent_cost_usd=paid_eq_cost,
            cache_hit=False
        )

        # Step 5: Clean JSON output (stripping markdown fences if present) and parse Pydantic envelope
        raw_content = getattr(response, "text", "") or "{}" if response else "{}"
        cleaned_json = raw_content.replace("```json", "").replace("```", "").strip()
        try:
            res_dict = json.loads(cleaned_json)
        except json.JSONDecodeError:
            res_dict = {"accepted": False, "document_type": "unknown", "reason": "Failed to parse Gemini JSON response", "data": None}

        accepted = res_dict.get("accepted", False)
        doc_type = res_dict.get("document_type", "unknown")
        reason = res_dict.get("reason")
        raw_data = res_dict.get("data")

        parsed_data = None
        if accepted and raw_data:
            if doc_type == "invoice":
                parsed_data = InvoiceData.model_validate(raw_data)
            elif doc_type == "mechanic_log":
                parsed_data = MechanicLogPage.model_validate(raw_data)
            elif doc_type == "meter_reading":
                parsed_data = MeterReadingData.model_validate(raw_data)
            else:
                parsed_data = raw_data

        q_score = calculate_quality_score(doc_type, parsed_data) if accepted else 0.98

        envelope = DocumentEnvelope(
            image_id=image_id,
            accepted=accepted,
            document_type=doc_type,
            quality_score=q_score,
            confidence=q_score,
            reason=reason,
            data=parsed_data,
            routing=RoutingMetadata(
                initial_model=self.model_name,
                final_model=self.model_name,
                fallback_used=False,
                fallback_reason=None
            )
        )

        return envelope, cost_record
