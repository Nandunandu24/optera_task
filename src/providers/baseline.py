"""
Baseline Vision Provider Implementation.
Executes exactly one primary multimodal API call per valid image to Google Gemini API
(gemini-3.5-flash-lite), handling classification, extraction, token logging,
and deterministic pre-check refusal of invalid/corrupt inputs.
"""

from pathlib import Path
from typing import Tuple, Optional
from dotenv import load_dotenv

from src.schemas import DocumentEnvelope
from src.cost_tracker import CostRecord
from src.providers.base import BaseVisionProvider
from src.providers.gemini import GeminiProvider, SYSTEM_PROMPT

load_dotenv()


class BaselineProvider(BaseVisionProvider):
    """Naive Baseline Provider executing 1 Gemini multimodal API call per valid image."""

    def __init__(self, model_name: str = "gemini-3.5-flash-lite", api_key: Optional[str] = None):
        self.model_name = model_name
        self.gemini_provider = GeminiProvider(model_name=self.model_name, api_key=api_key)

    def process_image(
        self,
        image_id: str,
        image_path: Path
    ) -> Tuple[DocumentEnvelope, Optional[CostRecord]]:
        envelope, cost_record = self.gemini_provider.process_image(image_id, image_path)
        if cost_record:
            cost_record.pipeline = "baseline"
        return envelope, cost_record
