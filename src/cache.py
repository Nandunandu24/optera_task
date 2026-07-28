"""
Deterministic Content-Addressed Caching Module.
Caches classification and extraction results based on SHA-256 image byte digests
and pipeline/model prompt versions.
"""

import json
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from src.schemas import DocumentEnvelope
from src.cost_tracker import CostRecord
from src.preprocessing import compute_sha256


class CacheManager:
    """Manages disk-backed JSON cache for extraction results."""

    def __init__(self, cache_dir: Path = Path("cache")):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits_count = 0

    def generate_key(self, image_bytes: bytes, pipeline_version: str = "v1", model_name: str = "") -> str:
        """Generates a unique deterministic cache key."""
        content_hash = compute_sha256(image_bytes)
        combined = f"{content_hash}_{pipeline_version}_{model_name}"
        return compute_sha256(combined.encode("utf-8"))

    def get(self, cache_key: str) -> Optional[Tuple[DocumentEnvelope, CostRecord]]:
        """Retrieves cached (DocumentEnvelope, CostRecord) if present."""
        cache_file = self.cache_dir / f"{cache_key}.json"
        if not cache_file.exists():
            return None

        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            envelope = DocumentEnvelope.model_validate(data["envelope"])
            cost_record = CostRecord.model_validate(data["cost_record"])
            
            # Mark cost record as cache hit
            cost_record.cache_hit = True
            cost_record.estimated_cost = 0.0 # Cache hits cost $0 for this execution
            cost_record.input_tokens = 0
            cost_record.output_tokens = 0
            
            self.hits_count += 1
            return envelope, cost_record

        except Exception:
            return None

    def put(self, cache_key: str, envelope: DocumentEnvelope, cost_record: CostRecord) -> None:
        """Saves (DocumentEnvelope, CostRecord) to disk cache."""
        cache_file = self.cache_dir / f"{cache_key}.json"
        payload = {
            "envelope": envelope.model_dump(),
            "cost_record": cost_record.model_dump()
        }
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to write cache entry '{cache_key}': {e}")
