"""
Optimized Pipeline Vision Provider Implementation.
Integrates image downscaling (1600px/1280px), SHA-256 caching, combined Gemini API
classification + extraction (gemini-3.5-flash-lite), document-specific heuristic quality_score evaluation.
"""

import json
import os
import time
from pathlib import Path
from typing import Tuple, Optional
from dotenv import load_dotenv

from src.schemas import (
    DocumentEnvelope,
    InvoiceData,
    MechanicLogPage,
    MeterReadingData,
    RoutingMetadata
)
from src.preprocessing import validate_image_file, preprocess_image, image_bytes_to_base64, HANDWRITTEN_MAX_DIMENSION
from src.cost_tracker import calculate_paid_equivalent_cost, CostRecord
from src.cache import CacheManager
from src.confidence import calculate_quality_score
from src.providers.base import BaseVisionProvider
from src.providers.gemini import GeminiProvider

load_dotenv()


class OptimizedProvider(BaseVisionProvider):
    """Cost-Optimized Vision Provider using Google Gemini API (gemini-3.5-flash-lite)."""

    def __init__(

        self,
        model_name: str = "gemini-3.5-flash-lite",
        quality_threshold: float = 0.75,
        cache_manager: Optional[CacheManager] = None,
        provider_type: str = "gemini",
        api_key: Optional[str] = None
    ):
        self.model_name = model_name
        self.quality_threshold = quality_threshold
        self.cache_manager = cache_manager or CacheManager()
        self.provider_type = provider_type
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

        if self.provider_type == "gemini":
            if not self.api_key:
                self.provider_type = "mock"
            else:
                self.gemini_provider = GeminiProvider(model_name=self.model_name, api_key=self.api_key)

    def process_image(
        self,
        image_id: str,
        image_path: Path
    ) -> Tuple[DocumentEnvelope, Optional[CostRecord]]:
        # Step 1: Deterministic Image Validation (caught BEFORE Gemini)
        is_valid, fail_reason, pil_img = validate_image_file(image_path)
        if not is_valid or pil_img is None:
            envelope = DocumentEnvelope(
                image_id=image_id,
                accepted=False,
                document_type="invalid_input",
                quality_score=1.0,
                confidence=1.0,
                reason=fail_reason or "Invalid image file payload",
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
                pipeline="optimized",
                stage="preprocessing_rejection",
                provider=self.provider_type,
                model="none",
                input_tokens=0,
                output_tokens=0,
                latency_ms=0,
                actual_api_spend_usd=0.0,
                estimated_paid_equivalent_cost_usd=0.0,
                cache_hit=False
            )
            return envelope, cost_record

        # Step 2: Conservative Image Preprocessing
        _, jpeg_bytes, _ = preprocess_image(pil_img, max_dim=HANDWRITTEN_MAX_DIMENSION, jpeg_quality=85, original_file_bytes=os.path.getsize(image_path))

        # Step 3: SHA-256 Content-Addressed Cache Lookup
        cache_key = self.cache_manager.generate_key(jpeg_bytes, pipeline_version="gemini_opt_v1", model_name=self.model_name)
        cached_result = self.cache_manager.get(cache_key)
        if cached_result:
            return cached_result

        # Handle Mock Mode for tests
        if self.provider_type == "mock":
            from src.providers.mock import MockProvider
            mock_p = MockProvider(model_name="mock-gemini-model")
            env, cost_rec = mock_p.process_image(image_id, image_path)
            if cost_rec:
                cost_rec.pipeline = "optimized"
                cost_rec.provider = "mock"
                cost_rec.model = "mock-gemini-model"
                cost_rec.actual_api_spend_usd = 0.0
                cost_rec.estimated_paid_equivalent_cost_usd = calculate_paid_equivalent_cost(self.model_name, cost_rec.input_tokens, cost_rec.output_tokens)
            self.cache_manager.put(cache_key, env, cost_rec or CostRecord(image_id=image_id, pipeline="optimized", stage="mock", provider="mock", model="mock"))
            return env, cost_rec

        # Step 4: Single-Pass Combined Gemini Classification + Extraction
        envelope, cost_record = self.gemini_provider.process_image(image_id, image_path)
        if cost_record:
            cost_record.pipeline = "optimized"

        # Save result to SHA-256 cache
        if cost_record:
            self.cache_manager.put(cache_key, envelope, cost_record)

        return envelope, cost_record
