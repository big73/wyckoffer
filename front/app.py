"""Streamlit Demo Application for YOLO Chartist Pattern Detection.

Provides an interactive user interface deployable on Streamlit Community Cloud,
connecting to a Colab FastAPI backend via Cloudflare Tunnel, with full Offline Demo Mode.
"""

import base64
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
import requests
import streamlit as st

# ── Project Taxonomy & Styling ───────────────────────────────────────────────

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

CLASS_COLORS: Dict[str, str] = {
    "head_and_shoulders": "#FF6384",
    "inverse_head_and_shoulders": "#36A2EB",
    "double_top": "#FFCE56",
    "double_bottom": "#4BC0C0",
    "triple_top": "#9966FF",
    "triple_bottom": "#FF9F40",
    "ascending_triangle": "#2ECC71",
    "descending_triangle": "#E74C3C",
    "symmetrical_triangle": "#9B59B6",
}

SAMPLES_DIR = Path(__file__).parent.parent / "samples"
DEFAULT_SAMPLES_FILE = SAMPLES_DIR / "precomputed_detections.json"


# ── Helper Functions ─────────────────────────────────────────────────────────


def load_precomputed_samples() -> Dict[str, Any]:
    """Load precomputed detection samples for offline demonstration."""
    if DEFAULT_SAMPLES_FILE.exists():
        try:
            with open(DEFAULT_SAMPLES_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            st.error(f"Error loading offline samples: {e}")
    return {}


def check_backend_health(api_url: str, timeout: float = 3.0) -> Tuple[bool, str]:
    """Check connectivity with the FastAPI model backend."""
    if not api_url or not api_url.strip():
        return False, "API URL is empty."

    clean_url = api_url.rstrip("/")
    health_endpoint = f"{clean_url}/health"

    try:
        resp = requests.get(health_endpoint, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("model_loaded", False):
                return True, "Connected: Model loaded and ready."
            return True, "Connected: Server active (model initializing)."
        return False, f"Server responded with status HTTP {resp.status_code}."
    except requests.exceptions.Timeout:
        return False, "Connection timed out. Check if Colab backend and tunnel are running."
    except requests.exceptions.RequestException as e:
        return False, f"Connection error: {e}"


def predict_chart_online(
    api_url: str,
    image_bytes: bytes,
    conf_threshold: float,
    iou_threshold: float,
    timeout: float = 15.0,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Send image and thresholds to the live FastAPI /predict endpoint."""
    clean_url = api_url.rstrip("/")
    predict_endpoint = f"{clean_url}/predict"

    files = {"file": ("chart.jpg", image_bytes, "image/jpeg")}
    data = {
        "conf_threshold": str(conf_threshold),
        "iou_threshold": str(iou_threshold),
    }

    try:
        resp = requests.post(predict_endpoint, files=files, data=data, timeout=timeout)
        if resp.status_code == 200:
            return resp.json(), None
        return None, f"Inference failed (HTTP {resp.status_code}): {resp.text}"
    except requests.exceptions.RequestException as e:
        return None, f"Network error communicating with backend: {e}"


def decode_base64_image(data_uri: str) -> Optional[Image.Image]:
    """Convert base64 data URI string into a PIL Image."""
    try:
        if "," in data_uri:
            data_uri = data_uri.split(",", 1)[1]
        img_bytes = base64.b64decode(data_uri)
        return Image.open(io.BytesIO(img_bytes))
    except Exception:
        return None


def render_class_badge(class_name: str) -> str:
    """Return an HTML badge for a canonical class with its matching color."""
    color = CLASS_COLORS.get(class_name, "#7F8C8D")
    return f'<span style="background-color: {color}; color: black; padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 0.85em;">{class_name}</span>'


# ── Streamlit UI Application ─────────────────────────────────────────────────


def main():
    st.set_page_config(
        page_title="YOLO Chartist Pattern Detection",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("📈 YOLO Technical Chartist Pattern Detection")
    st.markdown(
        "Real-time object detection for **9 canonical financial chart patterns** (Double Tops/Bottoms, "
        "Head & Shoulders, Triangles) fine-tuned on modern YOLO architectures."
    )

    # ── Sidebar Controls ─────────────────────────────────────────────────────
    st.sidebar.header("⚙️ Configuration & Model Settings")

    # Read default API URL from st.secrets (Streamlit Cloud) or env var (local)
    _default_api_url = ""
    try:
        _default_api_url = st.secrets.get("FASTAPI_API_URL", "")
    except FileNotFoundError:
        pass
    if not _default_api_url:
        _default_api_url = os.getenv("FASTAPI_API_URL", "")

    api_url = st.sidebar.text_input(
        "Colab Backend API URL",
        value=_default_api_url,
        placeholder="https://xxx.trycloudflare.com",
        help="Enter the public HTTPS Cloudflare Tunnel URL (e.g. https://*.trycloudflare.com) from your running Colab session.",
    )

    # ── Colab Bridge Quick Guide ─────────────────────────────────────────
    with st.sidebar.expander("🔗 Comment activer le Bridge Colab ?"):
        st.markdown(
            "1. Ouvrir le notebook **04_colab_bridge_quickstart.ipynb** "
            "sur [Google Colab](https://colab.research.google.com)\n"
            "2. Exécuter toutes les cellules (Runtime → Run all)\n"
            "3. Copier l'URL `https://xxx.trycloudflare.com` affichée\n"
            "4. Coller cette URL dans le champ ci-dessus\n\n"
            "📘 [Ouvrir le notebook bridge sur Colab]"
            "(https://colab.research.google.com/github/big73/wyckoffer/blob/main/04_colab_bridge_quickstart.ipynb)"
        )

    st.sidebar.markdown("---")

    conf_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help="Minimum confidence score required to display a detected pattern bounding box.",
    )

    iou_threshold = st.sidebar.slider(
        "IoU NMS Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help="Non-Maximum Suppression IoU threshold to eliminate duplicate overlapping boxes.",
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("🏷️ Canonical Pattern Classes")
    for c_name in CANONICAL_CLASSES:
        color = CLASS_COLORS.get(c_name, "#7F8C8D")
        st.sidebar.markdown(
            f'<div style="display: flex; align-items: center; margin-bottom: 4px;">'
            f'<div style="width: 14px; height: 14px; background-color: {color}; border-radius: 3px; margin-right: 8px;"></div>'
            f'<span style="font-size: 0.88em;">{c_name}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.sidebar.markdown("---")
    offline_mode = st.sidebar.toggle(
        "Offline Demo Mode",
        value=False,
        help="Enable to test with bundled pre-computed chart detections without requiring an active GPU backend.",
    )

    # ── Backend Health Check ─────────────────────────────────────────────────
    is_healthy = False
    health_msg = ""
    if not offline_mode:
        is_healthy, health_msg = check_backend_health(api_url)
        if not is_healthy:
            st.warning(
                f"⚠️ **Backend Unreachable**: {health_msg}\n\n"
                "To test the application immediately without an active Colab GPU runtime, "
                "toggle **Offline Demo Mode** in the sidebar."
            )
        else:
            st.success(f"🟢 **Backend Active**: {health_msg}")

    # ── Main Content Area ────────────────────────────────────────────────────
    chart_image: Optional[Image.Image] = None
    annotated_image: Optional[Image.Image] = None
    detections: List[Dict[str, Any]] = []
    inference_time_ms: float = 0.0

    if offline_mode or not is_healthy:
        st.subheader("🧪 Mode: Offline Interactive Demo")
        precomputed_samples = load_precomputed_samples()

        if not precomputed_samples:
            st.error("No offline samples found in `samples/` directory.")
            return

        sample_options = list(precomputed_samples.keys())
        selected_sample_key = st.selectbox(
            "Select Precomputed Sample Chart",
            sample_options,
            format_func=lambda k: precomputed_samples[k].get("title", k),
        )

        sample_data = precomputed_samples[selected_sample_key]
        sample_img_path = SAMPLES_DIR / selected_sample_key
        if sample_img_path.exists():
            chart_image = Image.open(sample_img_path)

        annotated_image = decode_base64_image(sample_data.get("annotated_image_base64", ""))
        detections = sample_data.get("detections", [])
        inference_time_ms = sample_data.get("inference_time_ms", 3.2)

    else:
        st.subheader("🚀 Mode: Live Colab GPU Inference")
        uploaded_file = st.file_uploader(
            "Upload a Financial Chart (Candlestick / OHLC)",
            type=["png", "jpg", "jpeg", "webp"],
            help="Upload an image of a financial price chart to detect chartist formations.",
        )

        if uploaded_file is not None:
            image_bytes = uploaded_file.getvalue()
            chart_image = Image.open(io.BytesIO(image_bytes))

            with st.spinner("Running YOLO model inference..."):
                response_json, err_msg = predict_chart_online(
                    api_url=api_url,
                    image_bytes=image_bytes,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                )

            if err_msg:
                st.error(err_msg)
            elif response_json:
                inference_time_ms = response_json.get("inference_time_ms", 0.0)
                detections = response_json.get("detections", [])
                annotated_image = decode_base64_image(response_json.get("annotated_image_base64", ""))

    # ── Display Visual Results ───────────────────────────────────────────────
    if chart_image is not None:
        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 📊 Original Uploaded Chart")
            st.image(chart_image, use_container_width=True)

        with col2:
            st.markdown(f"### 🎯 Detection Overlay ({len(detections)} pattern(s))")
            if annotated_image is not None:
                st.image(annotated_image, use_container_width=True)
            else:
                st.info("No detection overlay available.")

        # Latency & metrics badge
        st.markdown(
            f'<div style="background-color: #1E293B; padding: 10px 16px; border-radius: 8px; margin-top: 15px; margin-bottom: 20px; display: inline-block;">'
            f'⏱️ <b>Inference Latency:</b> <span style="color: #38BDF8; font-weight: bold;">{inference_time_ms:.1f} ms</span> &nbsp;|&nbsp; '
            f'🎯 <b>Detections Count:</b> <span style="color: #4ADE80; font-weight: bold;">{len(detections)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ── Detection Summary Table ──────────────────────────────────────────
        st.markdown("### 📋 Detection Summary Table")
        if detections:
            table_rows = []
            for det in detections:
                box = det.get("box", {})
                c_name = det.get("class_name", "unknown")
                table_rows.append({
                    "Class Name": c_name,
                    "Confidence": f"{det.get('confidence', 0.0) * 100:.1f}%",
                    "Bounding Box [x1, y1, x2, y2]": f"[{box.get('x1', 0.0)}, {box.get('y1', 0.0)}, {box.get('x2', 0.0)}, {box.get('y2', 0.0)}]",
                    "Center (Xc, Yc)": f"({box.get('x_center', 0.0)}, {box.get('y_center', 0.0)})",
                    "Dimensions (W × H)": f"{box.get('width', 0.0)} × {box.get('height', 0.0)} px",
                })
            df_table = pd.DataFrame(table_rows)
            st.dataframe(df_table, use_container_width=True)
        else:
            st.info("No chartist patterns detected above the confidence threshold.")


if __name__ == "__main__":
    main()
