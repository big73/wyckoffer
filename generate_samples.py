"""Generate precomputed offline samples for Streamlit Demo App."""

import base64
import io
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def create_chart(title: str, pattern_type: str) -> Image.Image:
    width, height = 640, 640
    img = Image.new("RGB", (width, height), color=(18, 22, 28))
    draw = ImageDraw.Draw(img)

    for y in range(50, height, 50):
        draw.line([(50, y), (width - 30, y)], fill=(30, 36, 46), width=1)
    for x in range(50, width, 60):
        draw.line([(x, 50), (x, height - 50)], fill=(30, 36, 46), width=1)

    draw.text((60, 20), f"Sample Financial Chart: {title}", fill=(200, 210, 225))

    np.random.seed(42 if pattern_type == "double_top" else (43 if pattern_type == "head_and_shoulders" else 44))
    n_candles = 35
    xs = np.linspace(70, width - 60, n_candles)

    if pattern_type == "double_top":
        prices = 300 + 40 * np.sin(np.linspace(0, 3 * np.pi, n_candles)) + np.random.normal(0, 5, n_candles)
        prices[10] = 420
        prices[11] = 425
        prices[21] = 422
        prices[22] = 424
    elif pattern_type == "head_and_shoulders":
        prices = 300 + 30 * np.sin(np.linspace(0, 3 * np.pi, n_candles)) + np.random.normal(0, 5, n_candles)
        prices[8] = 390
        prices[16] = 460
        prices[24] = 395
    else:
        prices = 320 + np.linspace(-60, 30, n_candles) * np.sin(np.linspace(0, 5 * np.pi, n_candles))
        prices[12:28] = 360 + np.sin(np.linspace(0, 4 * np.pi, 16)) * np.linspace(60, 5, 16)

    candle_w = 8
    for i in range(n_candles):
        x = xs[i]
        close = height - prices[i]
        open_p = close + np.random.choice([-1, 1]) * np.random.uniform(2, 12)
        high = min(open_p, close) - np.random.uniform(2, 15)
        low = max(open_p, close) + np.random.uniform(2, 15)

        is_green = close < open_p
        color = (38, 166, 154) if is_green else (239, 83, 80)

        draw.line([(x, high), (x, low)], fill=color, width=1)
        top, bot = min(open_p, close), max(open_p, close)
        draw.rectangle([(x - candle_w / 2, top), (x + candle_w / 2, bot)], fill=color, outline=color)

    return img


def create_overlay(img: Image.Image, detections: list, color_map: dict) -> Image.Image:
    overlay = img.copy()
    draw = ImageDraw.Draw(overlay)
    for det in detections:
        box = det["box"]
        c_name = det["class_name"]
        conf = det["confidence"]
        color = color_map.get(c_name, (0, 255, 128))
        draw.rectangle([(box["x1"], box["y1"]), (box["x2"], box["y2"])], outline=color, width=3)
        label = f"{c_name} {conf:.2f}"
        draw.rectangle([(box["x1"], max(0, box["y1"] - 20)), (box["x1"] + len(label) * 8 + 10, box["y1"])], fill=color)
        draw.text((box["x1"] + 5, max(0, box["y1"] - 18)), label, fill=(0, 0, 0))
    return overlay


def generate_all_samples():
    os.makedirs("samples", exist_ok=True)
    color_map = {
        "head_and_shoulders": (255, 99, 132),
        "inverse_head_and_shoulders": (54, 162, 235),
        "double_top": (255, 206, 86),
        "double_bottom": (75, 192, 192),
        "triple_top": (153, 102, 255),
        "triple_bottom": (255, 159, 64),
        "ascending_triangle": (46, 204, 113),
        "descending_triangle": (231, 76, 60),
        "symmetrical_triangle": (155, 89, 182),
    }

    samples_data = {}

    # 1. Double Top
    img1 = create_chart("BTC/USDT 4H - Resistance Rejection", "double_top")
    img1.save("samples/sample_double_top.png")
    det1 = [{
        "class_id": 2,
        "class_name": "double_top",
        "confidence": 0.92,
        "box": {"x1": 210.0, "y1": 180.0, "x2": 480.0, "y2": 370.0, "x_center": 345.0, "y_center": 275.0, "width": 270.0, "height": 190.0}
    }]
    overlay1 = create_overlay(img1, det1, color_map)
    buf1 = io.BytesIO()
    overlay1.save(buf1, format="JPEG")
    b64_1 = "data:image/jpeg;base64," + base64.b64encode(buf1.getvalue()).decode("utf-8")
    samples_data["sample_double_top.png"] = {
        "title": "Double Top Reversal (Crypto 4H)",
        "inference_time_ms": 3.4,
        "detections": det1,
        "annotated_image_base64": b64_1
    }

    # 2. Head & Shoulders
    img2 = create_chart("ETH/USDT 1D - Major Distribution Pattern", "head_and_shoulders")
    img2.save("samples/sample_head_and_shoulders.png")
    det2 = [{
        "class_id": 0,
        "class_name": "head_and_shoulders",
        "confidence": 0.88,
        "box": {"x1": 170.0, "y1": 140.0, "x2": 520.0, "y2": 380.0, "x_center": 345.0, "y_center": 260.0, "width": 350.0, "height": 240.0}
    }]
    overlay2 = create_overlay(img2, det2, color_map)
    buf2 = io.BytesIO()
    overlay2.save(buf2, format="JPEG")
    b64_2 = "data:image/jpeg;base64," + base64.b64encode(buf2.getvalue()).decode("utf-8")
    samples_data["sample_head_and_shoulders.png"] = {
        "title": "Head & Shoulders Top (Daily Horizon)",
        "inference_time_ms": 3.2,
        "detections": det2,
        "annotated_image_base64": b64_2
    }

    # 3. Symmetrical Triangle
    img3 = create_chart("SPY Daily - Volatility Compression", "triangle")
    img3.save("samples/sample_triangle.png")
    det3 = [{
        "class_id": 8,
        "class_name": "symmetrical_triangle",
        "confidence": 0.84,
        "box": {"x1": 240.0, "y1": 220.0, "x2": 510.0, "y2": 360.0, "x_center": 375.0, "y_center": 290.0, "width": 270.0, "height": 140.0}
    }]
    overlay3 = create_overlay(img3, det3, color_map)
    buf3 = io.BytesIO()
    overlay3.save(buf3, format="JPEG")
    b64_3 = "data:image/jpeg;base64," + base64.b64encode(buf3.getvalue()).decode("utf-8")
    samples_data["sample_triangle.png"] = {
        "title": "Symmetrical Triangle Consolidation",
        "inference_time_ms": 3.5,
        "detections": det3,
        "annotated_image_base64": b64_3
    }

    with open("samples/precomputed_detections.json", "w", encoding="utf-8") as f:
        json.dump(samples_data, f, indent=2)

    print("Offline samples generated successfully in samples/")


if __name__ == "__main__":
    generate_all_samples()
