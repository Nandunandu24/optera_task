"""
Explicit Router Logic Module.
Determines route selection (REJECT, CHEAP, STRONG escalation) based on preprocessor,
classification output, quality_score, and validation status.
"""

from typing import Tuple
from src.confidence import should_escalate, calculate_quality_score
from src.schemas import DocumentEnvelope


def determine_route(
    is_valid_image: bool,
    cheap_envelope: DocumentEnvelope,
    quality_threshold: float = 0.75
) -> Tuple[str, bool]:
    """
    Determines route execution path.
    
    Returns:
        (route_name, needs_escalation)
        route_name: "deterministic_reject" | "cheap_pass" | "strong_escalation"
    """
    if not is_valid_image:
        return "deterministic_reject", False

    if not cheap_envelope.accepted:
        # Non-document refusal returned from cheap model - no escalation needed
        return "cheap_pass", False

    # Check if quality score warrants escalation to strong model
    quality = cheap_envelope.confidence
    if should_escalate(quality, threshold=quality_threshold):
        return "strong_escalation", True

    return "cheap_pass", False
