"""Tests for the Streamlit demo application and offline demo mode."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest


def test_offline_samples_exist():
    """Verify that the bundled samples directory contains images and precomputed detections."""
    samples_dir = Path("samples")
    assert samples_dir.exists(), "samples/ directory must exist"

    json_path = samples_dir / "precomputed_detections.json"
    assert json_path.exists(), "precomputed_detections.json must exist"

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(data) >= 3, "At least 3 sample configurations must be precomputed"

    for filename, details in data.items():
        sample_img_path = samples_dir / filename
        assert sample_img_path.exists(), f"Sample image {filename} is missing"
        assert "detections" in details
        assert "annotated_image_base64" in details
        assert details["annotated_image_base64"].startswith("data:image/jpeg;base64,")


def test_app_helpers():
    """Test utility functions in front/app.py."""
    from front import app

    assert len(app.CANONICAL_CLASSES) == 9
    assert len(app.CLASS_COLORS) == 9

    # Verify color map covers all canonical classes
    for c in app.CANONICAL_CLASSES:
        assert c in app.CLASS_COLORS

    # Test load_precomputed_samples
    samples = app.load_precomputed_samples()
    assert len(samples) >= 3


def test_call_health_check_success():
    """Test health check helper returns true when server is responsive."""
    from front import app

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"status": "ok", "model_loaded": True, "classes": app.CANONICAL_CLASSES}

    with patch("requests.get", return_value=mock_resp):
        is_healthy, msg = app.check_backend_health("http://localhost:8000")
        assert is_healthy is True
        assert "ok" in msg.lower() or "connected" in msg.lower()


def test_call_health_check_failure():
    """Test health check helper returns false when server is unreachable."""
    from front import app
    import requests

    with patch("requests.get", side_effect=requests.exceptions.ConnectionError("Connection refused")):
        is_healthy, msg = app.check_backend_health("http://invalid-url:9999")
        assert is_healthy is False
        assert "unreachable" in msg.lower() or "connection" in msg.lower()
