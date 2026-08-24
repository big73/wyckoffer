"""Image reading, validation, and encoding utilities for the inference API."""

from __future__ import annotations

import base64
import io
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


def read_upload_image(content: bytes) -> np.ndarray:
    """Read uploaded image bytes and return an RGB numpy array.

    Raises:
        ValueError: If the image cannot be opened or decoded.
    """
    try:
        pil_img = Image.open(io.BytesIO(content)).convert("RGB")
        return np.array(pil_img)
    except Exception as e:
        raise ValueError(f"Invalid image file format or corrupt image data: {e}")


def encode_annotated_image(bgr_array: np.ndarray, quality: int = 90) -> str:
    """Encode a BGR numpy array to a base64 JPEG data URI string.

    Raises:
        RuntimeError: If the image encoding fails.
    """
    success, buffer = cv2.imencode(".jpg", bgr_array, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        raise RuntimeError("Failed to encode annotated overlay image.")

    base64_str = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{base64_str}"
