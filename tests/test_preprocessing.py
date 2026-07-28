"""
Unit tests for image preprocessing and validation.
Verifies deterministic rejection of HTML/corrupt files, image downscaling,
and SHA-256 hashing.
"""

from pathlib import Path
import pytest
from PIL import Image
from src.preprocessing import (
    validate_image_file,
    preprocess_image,
    compute_sha256
)


def test_validate_image_valid_jpeg(tmp_path: Path):
    img_path = tmp_path / "valid_test.jpg"
    img = Image.new("RGB", (200, 200), color="red")
    img.save(img_path, format="JPEG")

    is_valid, reason, pil_img = validate_image_file(img_path)
    assert is_valid is True
    assert reason is None
    assert pil_img is not None
    assert pil_img.size == (200, 200)


def test_validate_image_html_rejection(tmp_path: Path):
    html_path = tmp_path / "optera_doc_33.jpg"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write("<!doctype html><html><head><title>Not Found</title></head><body>404</body></html>")

    is_valid, reason, pil_img = validate_image_file(html_path)
    assert is_valid is False
    assert pil_img is None
    assert "Invalid image binary payload" in reason or "HTML" in reason


def test_validate_image_nonexistent_file(tmp_path: Path):
    no_file = tmp_path / "non_existent.jpg"
    is_valid, reason, pil_img = validate_image_file(no_file)
    assert is_valid is False
    assert pil_img is None
    assert "File does not exist" in reason


def test_preprocess_image_downscaling():
    large_img = Image.new("RGB", (3000, 2000), color="blue")
    optimized_img, jpeg_bytes, meta = preprocess_image(large_img, max_dim=1280)

    assert meta["original_width"] == 3000
    assert meta["original_height"] == 2000
    assert meta["processed_width"] == 1280
    assert meta["processed_height"] == 853
    assert meta["processed_byte_size"] > 0
    assert meta["original_byte_size"] > 0


def test_compute_sha256():
    data1 = b"optera_test_data"
    data2 = b"optera_test_data"
    data3 = b"different_data"

    assert compute_sha256(data1) == compute_sha256(data2)
    assert compute_sha256(data1) != compute_sha256(data3)
