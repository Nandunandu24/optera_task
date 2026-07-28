"""
Abstract Base Vision Provider Interface.
Isolates provider-specific model API implementations behind a common interface.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Tuple, Optional
from src.schemas import DocumentEnvelope
from src.cost_tracker import CostRecord


class BaseVisionProvider(ABC):
    """Abstract base class for vision model providers."""

    @abstractmethod
    def process_image(
        self,
        image_id: str,
        image_path: Path
    ) -> Tuple[DocumentEnvelope, Optional[CostRecord]]:
        """
        Process a single image through the provider model.
        
        Returns:
            Tuple of (DocumentEnvelope, CostRecord or None)
        """
        pass
