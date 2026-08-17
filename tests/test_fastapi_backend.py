"""Tests for the FastAPI YOLO Inference Backend."""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient


def create_dummy_image_bytes(format="JPEG", width=100, height=100, color=(255, 255, 255)) -> bytes:
    """Helper to generate dummy image bytes in memory."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch):
    """Fixture to provide a TestClient with a mocked YOLO model."""
    from fastapi_backend import app, set_model_and_classes

    mock_model = MagicMock()
    # Mock YOLO prediction result
    mock_box = MagicMock()
    mock_box.xyxy = np.array([[10.0, 20.0, 50.0, 60.0]])
    mock_box.xywh = np.array([[30.0, 40.0, 40.0, 40.0]])
    mock_box.conf = np.array([0.92])
    mock_box.cls = np.array([2])  # double_top
    mock_box.__len__ = MagicMock(return_value=1)

    mock_result = MagicMock()
    mock_result.boxes = mock_box
    mock_result.__len__ = MagicMock(return_value=1)
    # Mock plot method returning a valid image array
    dummy_plot = np.zeros((100, 100, 3), dtype=np.uint8)
    mock_result.plot.return_value = dummy_plot

    mock_model.return_value = [mock_result]
    mock_model.names = {0: "head_and_shoulders", 2: "double_top"}

    canonical_classes = [
        "head_and_shoulders",
        "inverse_head_and_shoulders",
        "double_top",
        "double_bottom",
        "triple_top",
        "triple_bottom",
        "ascending_triangle",
        "descending_triangle",
        "symmetrical_triangle",
    ]

    set_model_and_classes(mock_model, canonical_classes)
    return TestClient(app)


def test_health_endpoint(client):
    """Test GET /health returns 200 and model status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert len(data["classes"]) == 9


def test_predict_endpoint_valid_image(client):
    """Test POST /predict with a valid JPEG image."""
    img_bytes = create_dummy_image_bytes()
    files = {"file": ("chart.jpg", img_bytes, "image/jpeg")}
    data = {"conf_threshold": "0.30", "iou_threshold": "0.50"}

    response = client.post("/predict", files=files, data=data)
    assert response.status_code == 200
    result = response.json()

    assert "inference_time_ms" in result
    assert isinstance(result["inference_time_ms"], (int, float))
    assert "detections" in result
    assert isinstance(result["detections"], list)
    assert len(result["detections"]) == 1

    det = result["detections"][0]
    assert det["class_id"] == 2
    assert det["class_name"] == "double_top"
    assert det["confidence"] == pytest.approx(0.92, rel=1e-2)
    assert "box" in det
    assert det["box"]["x1"] == 10.0
    assert det["box"]["y1"] == 20.0
    assert det["box"]["x2"] == 50.0
    assert det["box"]["y2"] == 60.0

    assert "annotated_image_base64" in result
    assert result["annotated_image_base64"].startswith("data:image/jpeg;base64,")


def test_predict_endpoint_invalid_file(client):
    """Test POST /predict with non-image bytes returns 400 Bad Request."""
    files = {"file": ("corrupt.txt", b"not an image", "text/plain")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400
    assert "Invalid image" in response.json()["detail"]
