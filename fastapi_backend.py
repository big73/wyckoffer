"""FastAPI Inference Backend for YOLO Chartist Pattern Detection.

Provides asynchronous HTTP REST endpoints for health checks and real-time
bounding box inference with base64 overlay rendering, plus Colab background
runner and Cloudflare Tunnel helpers.
"""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import io
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from PIL import Image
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


def load_yolo_model(model_path: Optional[str] = None) -> Any:
    """Load and return a YOLO model instance."""
    try:
        from ultralytics import YOLO

        target_path = model_path or os.getenv(
            "YOLO_MODEL_PATH",
            "/content/drive/MyDrive/yolo_chartist/runs/yolo11s_chartist_final/weights/best.pt",
        )
        if not os.path.exists(target_path):
            target_path = "yolo11s.pt"
        return YOLO(target_path)
    except Exception as e:
        print(f"Warning: Could not load default YOLO model: {e}")
        return None


# ── Pydantic Schemas ─────────────────────────────────────────────────────────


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
    try:
        content = await file.read()
        pil_img = Image.open(io.BytesIO(content)).convert("RGB")
        img_np = np.array(pil_img)
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image file format or corrupt image data: {e}",
        )

    # Execute inference and record latency
    start_time = time.perf_counter()
    try:
        results = model(img_np, conf=conf_threshold, iou=iou_threshold)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error executing YOLO model inference: {e}",
        )
    inference_time_ms = (time.perf_counter() - start_time) * 1000.0

    detections: List[DetectionItem] = []
    annotated_bgr = None

    if results and len(results) > 0:
        res = results[0]
        # Generate plotted overlay image (in BGR format from Ultralytics)
        annotated_bgr = res.plot()

        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.array(boxes.xyxy)
            xywh_arr = boxes.xywh.cpu().numpy() if hasattr(boxes.xywh, "cpu") else np.array(boxes.xywh)
            conf_arr = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.array(boxes.conf)
            cls_arr = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.array(boxes.cls)

            for i in range(len(xyxy_arr)):
                class_id = int(cls_arr[i])
                class_name = (
                    classes[class_id]
                    if class_id < len(classes)
                    else (model.names.get(class_id, f"class_{class_id}") if hasattr(model, "names") else f"class_{class_id}")
                )

                x1, y1, x2, y2 = map(float, xyxy_arr[i])
                xc, yc, w, h = map(float, xywh_arr[i])

                box_obj = DetectionBox(
                    x1=round(x1, 2),
                    y1=round(y1, 2),
                    x2=round(x2, 2),
                    y2=round(y2, 2),
                    x_center=round(xc, 2),
                    y_center=round(yc, 2),
                    width=round(w, 2),
                    height=round(h, 2),
                )

                detections.append(
                    DetectionItem(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=round(float(conf_arr[i]), 4),
                        box=box_obj,
                    )
                )

    # Encode annotated overlay image to base64 JPEG
    if annotated_bgr is None:
        # Fallback to original image if no annotation generated
        annotated_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    success, buffer = cv2.imencode(".jpg", annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode annotated overlay image.")

    base64_str = base64.b64encode(buffer).decode("utf-8")
    annotated_data_uri = f"data:image/jpeg;base64,{base64_str}"

    return PredictResponse(
        inference_time_ms=round(inference_time_ms, 2),
        detections=detections,
        annotated_image_base64=annotated_data_uri,
    )


# ── Colab & Cloudflare Tunnel Helpers ────────────────────────────────────────


def start_colab_server(port: int = 8000, model_path: Optional[str] = None) -> threading.Thread:
    """Start uvicorn server in a non-blocking daemon background thread."""
    import uvicorn

    if model_path:
        app.state.model = load_yolo_model(model_path)

    config = uvicorn.Config(app=app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    print(f"FastAPI server started on http://127.0.0.1:{port}")
    return thread


def start_cloudflared_tunnel(port: int = 8000) -> Optional[str]:
    """Download cloudflared binary if necessary, establish tunnel, and return public HTTPS URL."""
    cloudflared_path = Path("/tmp/cloudflared")
    if not cloudflared_path.exists():
        print("Downloading cloudflared tunnel client...")
        subprocess.run(
            [
                "wget",
                "-q",
                "-nc",
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                "-O",
                str(cloudflared_path),
            ],
            check=True,
        )
        subprocess.run(["chmod", "+x", str(cloudflared_path)], check=True)

    print(f"Opening Cloudflare tunnel to http://127.0.0.1:{port}...")
    proc = subprocess.Popen(
        [str(cloudflared_path), "tunnel", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    tunnel_url = None
    # Wait up to 30 seconds for the public trycloudflare.com URL
    start_time = time.time()
    while time.time() - start_time < 30:
        line = proc.stdout.readline() if proc.stdout else ""
        if not line:
            time.sleep(0.5)
            continue
        match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
        if match:
            tunnel_url = match.group(0)
            break

    if tunnel_url:
        print(f"\n=======================================================")
        print(f" Public Tunnel URL : {tunnel_url}")
        print(f" API Documentation : {tunnel_url}/docs")
        print(f"=======================================================\n")
    else:
        print("Warning: Cloudflare tunnel started, but public URL could not be automatically extracted.")

    return tunnel_url


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("fastapi_backend:app", host="0.0.0.0", port=8000, reload=True)
