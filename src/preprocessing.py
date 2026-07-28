"""
Image Preprocessing and Validation Module.
Handles conservative image validation, EXIF orientation correction,
aspect-ratio-preserving downscaling, base64 encoding, and SHA-256 byte hashing.
"""

import base64
import hashlib
import io
import os
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from PIL import Image, ImageOps

# Configurable maximum dimension for handwritten pages (benchmarking 1600px / 1280px / original)
HANDWRITTEN_MAX_DIMENSION = int(os.environ.get("HANDWRITTEN_MAX_DIMENSION", "1600"))


def validate_image_file(file_path: Path) -> Tuple[bool, Optional[str], Optional[Image.Image]]:
    """
    Deterministically validates if a file is a readable image payload.
    
    Traps non-image files (such as Cloudflare HTML 404 responses or corrupt binaries)
    BEFORE any API or model call.
    
    Returns:
        (is_valid, failure_reason, opened_pil_image)
    """
    if not file_path.exists():
        return False, f"File does not exist: {file_path}", None

    try:
        # Read raw bytes to check for obvious HTML or non-binary headers
        with open(file_path, "rb") as f:
            header = f.read(512)
            if b"<!doctype html>" in header.lower() or b"<html" in header.lower():
                return False, "Invalid image binary payload (HTML 404 / network error page)", None

        # Attempt to open and verify image via Pillow
        im = Image.open(file_path)
        im.verify()
        
        # Re-open after verify (Pillow requirement)
        im = Image.open(file_path)
        im = ImageOps.exif_transpose(im) # Correct EXIF orientation
        
        # Keep RGB mode to preserve colored handwriting (red/green/blue/black ink)
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
            
        return True, None, im

    except Exception as e:
        return False, f"Deterministic image validation failed: {str(e)}", None


def preprocess_image(
    image: Image.Image,
    max_dim: int = HANDWRITTEN_MAX_DIMENSION,
    jpeg_quality: int = 85,
    original_file_bytes: Optional[int] = None
) -> Tuple[Image.Image, bytes, Dict[str, Any]]:
    """
    Conservative aspect-ratio-preserving image preprocessor.
    
    Does NOT convert to grayscale, crop aggressively, or sharpen/threshold.
    Preserves colored handwriting and visual table layout.
    
    Returns:
        (optimized_pil_image, jpeg_bytes, metadata)
    """
    orig_w, orig_h = image.size
    
    # Calculate target dimensions maintaining aspect ratio
    if max_dim > 0 and max(orig_w, orig_h) > max_dim:
        scale = max_dim / float(max(orig_w, orig_h))
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        resampled_im = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    else:
        new_w, new_h = orig_w, orig_h
        resampled_im = image.copy()

    # Convert to RGB to ensure colored ink (red, green, blue, black) is preserved
    if resampled_im.mode != "RGB":
        resampled_im = resampled_im.convert("RGB")

    buffer = io.BytesIO()
    resampled_im.save(buffer, format="JPEG", quality=jpeg_quality)
    jpeg_bytes = buffer.getvalue()

    orig_bytes = original_file_bytes if original_file_bytes is not None else len(jpeg_bytes)

    metadata = {
        "original_width": orig_w,
        "original_height": orig_h,
        "processed_width": new_w,
        "processed_height": new_h,
        "original_byte_size": orig_bytes,
        "processed_byte_size": len(jpeg_bytes),
    }

    return resampled_im, jpeg_bytes, metadata


def image_bytes_to_base64(jpeg_bytes: bytes) -> str:
    """Encodes JPEG bytes into base64 string for vision API requests."""
    return base64.b64encode(jpeg_bytes).decode("utf-8")


def compute_sha256(data_bytes: bytes) -> str:
    """Computes SHA-256 digest of image bytes for content-addressed caching."""
    return hashlib.sha256(data_bytes).hexdigest()
