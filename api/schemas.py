"""Pydantic schemas and shared constants for the YOLO Chartist API."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field

# 9 Canonical classes from project specifications
CANONICAL_CLASSES: List[str] = [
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


class DetectionBox(BaseModel):
    """Bounding box coordinates for detected pattern."""

    x1: float = Field(..., description="Top-left X coordinate in pixels")
    y1: float = Field(..., description="Top-left Y coordinate in pixels")
    x2: float = Field(..., description="Bottom-right X coordinate in pixels")
    y2: float = Field(..., description="Bottom-right Y coordinate in pixels")
    x_center: float = Field(..., description="Box center X coordinate in pixels")
    y_center: float = Field(..., description="Box center Y coordinate in pixels")
    width: float = Field(..., description="Box width in pixels")
    height: float = Field(..., description="Box height in pixels")


class DetectionItem(BaseModel):
    """Single pattern detection record."""

    class_id: int = Field(..., description="Zero-indexed canonical class identifier")
    class_name: str = Field(..., description="Canonical class name")
    confidence: float = Field(..., description="Detection confidence score in range [0, 1]")
    box: DetectionBox


class PredictResponse(BaseModel):
    """Response payload for POST /predict endpoint."""

    inference_time_ms: float = Field(..., description="End-to-end model inference duration in milliseconds")
    detections: List[DetectionItem] = Field(..., description="List of detected chartist patterns")
    annotated_image_base64: str = Field(..., description="Base64 data URI (data:image/jpeg;base64,...) of annotated image")


class HealthResponse(BaseModel):
    """Response payload for GET /health endpoint."""

    status: str = Field(..., description="Liveness status string")
    model_loaded: bool = Field(..., description="True if a YOLO model instance is actively loaded in memory")
    classes: List[str] = Field(..., description="List of recognized canonical class names")
