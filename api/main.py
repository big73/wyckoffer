"""FastAPI application for YOLO Chartist Pattern Detection.

Provides asynchronous HTTP REST endpoints for health checks and real-time
bounding box inference with base64 overlay rendering.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from api.models.yolo_model import load_yolo_model, predict_chart
from api.preprocess.image import encode_annotated_image, read_upload_image
from api.schemas import (
    CANONICAL_CLASSES,
    HealthResponse,
    PredictResponse,
)


# ── Lifespan & FastAPI App ───────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager to load the model into app.state on server startup."""
    if not hasattr(app.state, "model") or app.state.model is None:
        app.state.model = load_yolo_model()
    if not hasattr(app.state, "classes") or app.state.classes is None:
        app.state.classes = CANONICAL_CLASSES
    yield


app = FastAPI(
    title="YOLO Chartist Pattern Detection API",
    description="Asynchronous backend providing real-time chartist pattern detection.",
    version="1.0.0",
    lifespan=lifespan,
)

# Initialize default app.state attributes
app.state.model = None
app.state.classes = CANONICAL_CLASSES

# Enable permissive CORS for Streamlit frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Dependency Injection ─────────────────────────────────────────────────────


def get_model_and_classes(request: Request) -> Tuple[Any, List[str]]:
    """Dependency to retrieve model instance and classes from app.state."""
    model = getattr(request.app.state, "model", None)
    classes = getattr(request.app.state, "classes", CANONICAL_CLASSES)
    return model, classes


def set_model_and_classes(model: Any, classes: Optional[List[str]] = None) -> None:
    """Explicitly inject a loaded YOLO model and class list into app.state."""
    app.state.model = model
    if classes is not None:
        app.state.classes = classes


# ── Endpoints ────────────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse)
async def health_check(
    deps: Tuple[Any, List[str]] = Depends(get_model_and_classes)
) -> HealthResponse:
    """Liveness probe reporting model status and canonical taxonomy."""
    model, classes = deps
    return HealthResponse(
        status="ok",
        model_loaded=model is not None,
        classes=classes,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict_chart_patterns(
    file: UploadFile = File(..., description="Chart image file (JPEG, PNG, WEBP)"),
    conf_threshold: float = Form(0.25, description="Confidence threshold [0.10, 0.90]"),
    iou_threshold: float = Form(0.45, description="IoU NMS threshold [0.10, 0.90]"),
    deps: Tuple[Any, List[str]] = Depends(get_model_and_classes),
) -> PredictResponse:
    """Perform YOLO pattern detection on an uploaded financial chart image."""
    model, classes = deps
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not initialized on the server.",
        )

    # Read and validate image content
    content = await file.read()
    try:
        img_np = read_upload_image(content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Execute inference
    try:
        detections, annotated_bgr, inference_time_ms = predict_chart(
            model, img_np, classes, conf_threshold, iou_threshold
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error executing YOLO model inference: {e}",
        )

    # Encode annotated overlay image to base64 JPEG
    if annotated_bgr is None:
        # Fallback to original image if no annotation generated
        annotated_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    try:
        annotated_data_uri = encode_annotated_image(annotated_bgr)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    return PredictResponse(
        inference_time_ms=round(inference_time_ms, 2),
        detections=detections,
        annotated_image_base64=annotated_data_uri,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
