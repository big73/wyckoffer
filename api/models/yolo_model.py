"""YOLO model loading and chart pattern inference."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from api.schemas import CANONICAL_CLASSES, DetectionBox, DetectionItem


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


def predict_chart(
    model: Any,
    img_np: np.ndarray,
    classes: List[str],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> Tuple[List[DetectionItem], Optional[np.ndarray], float]:
    """Run YOLO inference on a numpy image array.

    Returns:
        Tuple of (detections list, annotated BGR image or None, inference_time_ms).
    """
    start_time = time.perf_counter()
    results = model(img_np, conf=conf_threshold, iou=iou_threshold)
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

    return detections, annotated_bgr, inference_time_ms
