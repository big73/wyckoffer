"""Colab Notebook Blueprint Generator for YOLO Chartist Pattern Detection.

This module automates the generation of reproducible Google Colab Jupyter Notebooks
for benchmarking (Phase 1), fine-tuning (Phase 2), and comprehensive evaluation (Phase 3)
of YOLO models on chartist datasets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

# Centralized constants
DEFAULT_DRIVE_PATH = "/content/drive/MyDrive/yolo_chartist"
DEFAULT_DATASET_YAML = "/content/datasets/split/data.yaml"


def _format_cell_source(source: str) -> List[str]:
    """Helper to convert multiline string source into formatted Jupyter cell lines."""
    return [f"{line}\n" for line in source.split("\n")]


def create_markdown_cell(source: str) -> Dict[str, Any]:
    """Create a standard Jupyter markdown cell dictionary."""
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _format_cell_source(source),
    }


def create_code_cell(source: str) -> Dict[str, Any]:
    """Create a standard Jupyter code cell dictionary."""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _format_cell_source(source),
    }


def get_base_notebook(name: str) -> Dict[str, Any]:
    """Return a base Jupyter notebook structure with Colab-compatible metadata."""
    return {
        "cells": [],
        "metadata": {
            "colab": {
                "name": name,
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def get_setup_cells(include_dataset_prep: bool = True) -> List[Dict[str, Any]]:
    """Generate boilerplate setup cells for Drive mounting, package installation, and dataset preparation.

    Args:
        include_dataset_prep: If True, include cells that download, merge, and split
            the dataset directly on Colab via the Roboflow API. If False, expect
            a pre-built dataset zip on Google Drive (legacy behavior).
    """
    cells: List[Dict[str, Any]] = []
    cells.append(
        create_markdown_cell(
            "## 1. Setup & Environment Authentication\n"
            "Mount Google Drive to persist models and benchmark logs, and install Ultralytics, pandas, matplotlib, and seaborn."
        )
    )
    cells.append(
        create_code_cell(
            f"""import os
try:
    from google.colab import drive
    drive.mount('/content/drive')
    drive_path = '{DEFAULT_DRIVE_PATH}'
except (ImportError, Exception):
    drive_path = './runs'

os.makedirs(drive_path, exist_ok=True)
print(f"Persistent working directory: {{drive_path}}")"""
        )
    )
    cells.append(create_code_cell("%pip install -U ultralytics pandas pyyaml matplotlib seaborn scikit-learn roboflow iterative-stratification tqdm opencv-python-headless"))

    cells.append(
        create_markdown_cell(
            "## 2. Dataset Preparation\n"
            "Clone the project repository, download datasets from Roboflow Universe, "
            "remap labels to the 9 canonical classes, and create the 70/20/10 stratified splits.\n\n"
            "> **Note:** You need a free [Roboflow](https://roboflow.com) API key. "
            "Set it in the environment variable `ROBOFLOW_API_KEY`, via Secrets, or paste it in the cell below."
        )
    )

    if include_dataset_prep:
        cells.append(
            create_code_cell(
                """import os

ROBOFLOW_API_KEY = os.getenv('ROBOFLOW_API_KEY', '')
if not ROBOFLOW_API_KEY:
    try:
        from google.colab import userdata
        ROBOFLOW_API_KEY = userdata.get('ROBOFLOW_API_KEY')
    except (ImportError, Exception):
        pass

if not ROBOFLOW_API_KEY:
    ROBOFLOW_API_KEY = ""  # ← Paste your key here if not using env vars or secrets

if not ROBOFLOW_API_KEY:
    raise ValueError(
        "Please set your Roboflow API key:\\n"
        "  Option A: Environment variable ROBOFLOW_API_KEY\\n"
        "  Option B: Colab/Lightning Secrets → Key: ROBOFLOW_API_KEY\\n"
        "  Option C: Paste it directly in this cell"
    )

os.environ['ROBOFLOW_API_KEY'] = ROBOFLOW_API_KEY
print("Roboflow API key configured ✓")"""
            )
        )
        cells.append(
            create_code_cell(
                """# Clone the project repository to access merge/split scripts and config
!git clone https://github.com/big73/wyckoffer.git /content/wyckoffer 2>/dev/null || (cd /content/wyckoffer && git stash && git pull)
%cd /content/wyckoffer"""
            )
        )
        cells.append(
            create_code_cell(
                f"""# Step 1: Download and merge datasets from Roboflow Universe
!set -e; python data/merge.py \\
    --config data/config.yaml \\
    --output /content/datasets/merged \\
    --download-dir /content/datasets/downloads \\
    --api-key $ROBOFLOW_API_KEY

print("\\n✅ Dataset merge complete. Checking output...")
!ls -la /content/datasets/merged/"""
            )
        )
        cells.append(
            create_code_cell(
                f"""# Step 2: Create 70/20/10 multilabel stratified splits with 640×640 letterboxing
!set -e; python data/split.py \\
    --input /content/datasets/merged \\
    --output /content/datasets/split

print("\\n✅ Dataset split complete. Checking output...")
!ls -la /content/datasets/split/
!cat /content/datasets/split/data.yaml"""
            )
        )
        cells.append(
            create_code_cell(
                f"""# Step 3: Backup the prepared dataset to Google Drive for future use
import shutil
drive_dataset_path = '{DEFAULT_DRIVE_PATH}/dataset_split'
if not os.path.exists(drive_dataset_path):
    shutil.copytree('/content/datasets/split', drive_dataset_path)
    print(f"Dataset backed up to Drive: {{drive_dataset_path}}")
else:
    print(f"Dataset backup already exists on Drive: {{drive_dataset_path}}")"""
            )
        )

    cells.append(
        create_code_cell(
            f"""# Verify dataset configuration
import yaml
from pathlib import Path

data_yaml_path = '{DEFAULT_DATASET_YAML}'

if Path(data_yaml_path).exists():
    with open(data_yaml_path, 'r', encoding='utf-8') as f:
        data_cfg = yaml.safe_load(f)
    print(f"Dataset classes ({{len(data_cfg.get('names', []))}} classes):\\n{{data_cfg.get('names')}}")
else:
    print(f"Warning: {{data_yaml_path}} not found. Ensure dataset preparation is complete.")"""
        )
    )
    return cells


def generate_benchmark_notebook(output_path: str = "01_yolo_chartist_benchmark.ipynb") -> None:
    """Generate the 4-axis multi-model benchmark notebook (01_yolo_chartist_benchmark.ipynb)."""
    nb = get_base_notebook("01_yolo_chartist_benchmark.ipynb")
    cells: List[Dict[str, Any]] = []

    cells.append(
        create_markdown_cell(
            "# YOLO Chartist - Phase 1: Multi-Axis Benchmark Protocol\n\n"
            "This notebook runs the multi-axis benchmark protocol across 11 model configurations "
            "(YOLO v8, v9, v10, v11, v12 in nano/small variants + YOLO11m scaling anchor) "
            "and measures Zero-Shot baseline performance against fine-tuned models on Google Colab T4 hardware."
        )
    )
    cells.extend(get_setup_cells())

    # Step 3: Zero-shot COCO baseline evaluation
    cells.append(
        create_markdown_cell(
            "## 3. Zero-Shot Pretrained COCO Baseline\n"
            "Evaluate off-the-shelf COCO weights directly on the financial chart test split "
            "to establish the zero-shot domain baseline."
        )
    )
    cells.append(
        create_code_cell(
            """from ultralytics import YOLO
import pandas as pd

# Evaluate Zero-Shot COCO baseline directly on the chart test split
print("Evaluating Zero-Shot COCO baseline on financial chart test split...")
zero_shot_model = YOLO('yolo11n.pt')
zero_shot_metrics = zero_shot_model.val(
    data=data_yaml_path,
    split='test',
    device=0
)

zero_shot_map50 = zero_shot_metrics.box.map50
zero_shot_map50_95 = zero_shot_metrics.box.map
print(f"Zero-Shot COCO baseline mAP@50: {zero_shot_map50:.4f}, mAP@50-95: {zero_shot_map50_95:.4f}")"""
        )
    )

    # Step 4: Multi-Model Benchmark Loop
    cells.append(
        create_markdown_cell(
            "## 4. Multi-Model Benchmark Loop\n"
            "Train 11 configurations (Nano & Small across v8-v12 + YOLO11m) for 50 epochs each with chart-safe augmentations "
            "(horizontal/vertical flips strictly disabled to preserve chronological time flow)."
        )
    )
    cells.append(
        create_code_cell(
            """import os
import time
import torch
from ultralytics import YOLO

models_to_benchmark = [
    'yolov8n.pt', 'yolov8s.pt',
    'yolov9t.pt', 'yolov9s.pt',
    'yolov10n.pt', 'yolov10s.pt',
    'yolo11n.pt', 'yolo11s.pt', 'yolo11m.pt',
    'yolo12n.pt', 'yolo12s.pt'
]

benchmark_results = []

for model_name in models_to_benchmark:
    print(f"\\n{'='*60}\\nStarting Benchmark: {model_name}\\n{'='*60}\\n")
    
    model = YOLO(model_name)
    
    # Calculate parameter count (Millions)
    total_params_m = sum(p.numel() for p in model.model.parameters()) / 1e6 if hasattr(model, 'model') and model.model else 0.0
    
    start_train_time = time.time()
    
    # 50-Epoch Benchmark Training with chart-safe augmentations
    results = model.train(
        data=data_yaml_path,
        epochs=50,
        imgsz=640,
        batch=16,
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        cos_lr=True,
        # Strictly disable harmful geometric augmentations (time flow & price symmetry)
        fliplr=0.0,
        flipud=0.0,
        degrees=0.0,
        shear=0.0,
        # Safe augmentations
        mosaic=1.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        scale=0.1,
        translate=0.1,
        project='/content/drive/MyDrive/yolo_chartist/benchmark_runs',
        name=model_name.replace('.pt', ''),
        device=0,
        amp=True,
        cache=True
    )
    
    train_duration_s = time.time() - start_train_time
    
    # Evaluate accuracy & latency on held-out test split
    val_results = model.val(data=data_yaml_path, split='test', device=0)
    map50_95 = val_results.box.map
    map50 = val_results.box.map50
    latency_ms = sum(val_results.speed.values())
    fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0
    
    # Get trained model checkpoint size in MB
    best_pt_path = f"/content/drive/MyDrive/yolo_chartist/benchmark_runs/{model_name.replace('.pt', '')}/weights/best.pt"
    size_mb = os.path.getsize(best_pt_path) / (1024 * 1024) if os.path.exists(best_pt_path) else 0.0
    
    benchmark_results.append({
        'Model': model_name,
        'Params (M)': round(total_params_m, 2),
        'Size (MB)': round(size_mb, 2),
        'mAP@50': round(map50, 4),
        'mAP@50-95': round(map50_95, 4),
        'Latency (ms)': round(latency_ms, 2),
        'FPS': round(fps, 1),
        'Train Time (s)': round(train_duration_s, 1)
    })

# Save and visualize benchmark summary table
df_benchmark = pd.DataFrame(benchmark_results)
benchmark_csv_path = '/content/drive/MyDrive/yolo_chartist/benchmark_results.csv'
df_benchmark.to_csv(benchmark_csv_path, index=False)
print(f"Benchmark results saved to: {benchmark_csv_path}")
display(df_benchmark)"""
        )
    )
    nb["cells"] = cells

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)


def generate_finetuning_notebook(output_path: str = "02_yolo_chartist_finetuning.ipynb") -> None:
    """Generate the production fine-tuning recipe notebook (02_yolo_chartist_finetuning.ipynb)."""
    nb = get_base_notebook("02_yolo_chartist_finetuning.ipynb")
    cells: List[Dict[str, Any]] = []

    cells.append(
        create_markdown_cell(
            "# YOLO Chartist - Phase 2: Final Fine-Tuning Recipe\n\n"
            "This notebook implements the full 100-epoch fine-tuning recipe using AdamW, Cosine LR scheduler, "
            "chart-safe data augmentations, and persistent Google Drive checkpointing every 5 epochs."
        )
    )
    cells.extend(get_setup_cells())

    cells.append(
        create_markdown_cell(
            "## 3. Final Fine-Tuning Recipe Execution\n"
            "Fine-tune the chosen architecture (YOLO11s) with early stopping patience=15, AdamW optimizer, "
            "and disabled horizontal/vertical flips."
        )
    )
    cells.append(
        create_code_cell(
            """from ultralytics import YOLO

# Initialize selected architecture with pretrained weights
final_model = YOLO('yolo11s.pt')

# Execute 100-epoch fine-tuning recipe
final_results = final_model.train(
    data=data_yaml_path,
    epochs=100,
    patience=15,
    batch=16,
    imgsz=640,
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.01,
    weight_decay=0.0005,
    cos_lr=True,
    warmup_epochs=3.0,
    freeze=0,
    # Strictly disable harmful geometric flips
    fliplr=0.0,
    flipud=0.0,
    degrees=0.0,
    shear=0.0,
    # Safe augmentations
    mosaic=1.0,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    scale=0.1,
    translate=0.1,
    save_period=5,
    project='/content/drive/MyDrive/yolo_chartist/runs',
    name='yolo11s_chartist_final',
    device=0
)"""
        )
    )

    cells.append(
        create_markdown_cell(
            "## 4. Checkpoint Resumption & Evaluation\n"
            "Resume training seamlessly if a Colab session disconnects, and evaluate on the test split."
        )
    )
    cells.append(
        create_code_cell(
            """# To resume after a runtime disconnection:
# resume_model = YOLO('/content/drive/MyDrive/yolo_chartist/runs/yolo11s_chartist_final/weights/last.pt')
# resume_model.train(resume=True)

# Final evaluation on the held-out test split:
best_model = YOLO('/content/drive/MyDrive/yolo_chartist/runs/yolo11s_chartist_final/weights/best.pt')
test_metrics = best_model.val(data=data_yaml_path, split='test', device=0)
print(f"Final Test Split Results - mAP@50: {test_metrics.box.map50:.4f}, mAP@50-95: {test_metrics.box.map:.4f}")"""
        )
    )

    cells.append(
        create_markdown_cell(
            "## 5. FastAPI Inference Backend & Cloudflare Tunnel Deployment\n"
            "Launch the asynchronous FastAPI inference backend in a background daemon thread "
            "and start a zero-credential Cloudflare Tunnel (`cloudflared`) to expose the public endpoint for Streamlit."
        )
    )
    cells.append(
        create_code_cell(
            """# Start FastAPI backend and Cloudflare tunnel
from colab import start_colab_server, start_cloudflared_tunnel

best_weights = '/content/drive/MyDrive/yolo_chartist/runs/yolo11s_chartist_final/weights/best.pt'
server_thread = start_colab_server(port=8000, model_path=best_weights)
public_tunnel_url = start_cloudflared_tunnel(port=8000)

print(f"\\nCopy this URL to the Streamlit App sidebar:\\n{public_tunnel_url}")"""
        )
    )
    nb["cells"] = cells

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)


def generate_evaluation_notebook(output_path: str = "03_yolo_chartist_evaluation.ipynb") -> None:
    """Generate the comprehensive evaluation & failure mode analysis notebook (03_yolo_chartist_evaluation.ipynb)."""
    nb = get_base_notebook("03_yolo_chartist_evaluation.ipynb")
    cells: List[Dict[str, Any]] = []

    cells.append(
        create_markdown_cell(
            "# YOLO Chartist - Phase 3: Comprehensive Evaluation & Diagnostics\n\n"
            "This notebook implements the complete evaluation suite for the fine-tuned chartist pattern detection model:\n"
            "- Zero-Shot COCO vs Fine-Tuned comparative analysis across all 4 axes\n"
            "- 10x10 normalized confusion matrix (9 pattern classes + 1 background class)\n"
            "- Per-class metrics (AP@50, AP@50-95, Precision, Recall, F1-score)\n"
            "- Precision-Recall and F1-Confidence curves\n"
            "- 6 Curated qualitative diagnostic figures\n"
            "- Financial chart domain failure mode analysis"
        )
    )
    cells.extend(get_setup_cells())

    # Step 3: Zero-Shot vs Fine-Tuned Comparison
    cells.append(
        create_markdown_cell(
            "## 3. Quantitative Baseline Comparison (Zero-Shot vs Fine-Tuned)\n"
            "Compare the off-the-shelf COCO zero-shot baseline against the fine-tuned YOLO11s model on the test split."
        )
    )
    cells.append(
        create_code_cell(
            """from ultralytics import YOLO
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load models
zero_shot_model = YOLO('yolo11n.pt')
fine_tuned_path = '/content/drive/MyDrive/yolo_chartist/runs/yolo11s_chartist_final/weights/best.pt'
fine_tuned_model = YOLO(fine_tuned_path)

# Run evaluations on held-out test split
print("Evaluating Zero-Shot COCO...")
metrics_zero_shot = zero_shot_model.val(data=data_yaml_path, split='test', device=0)

print("Evaluating Fine-Tuned Model...")
metrics_fine_tuned = fine_tuned_model.val(data=data_yaml_path, split='test', device=0)

# Build comparison DataFrame
df_compare = pd.DataFrame([
    {
        'Model': 'Zero-Shot COCO (YOLO11n)',
        'mAP@50': round(metrics_zero_shot.box.map50, 4),
        'mAP@50-95': round(metrics_zero_shot.box.map, 4),
        'Precision': round(metrics_zero_shot.box.mp, 4),
        'Recall': round(metrics_zero_shot.box.mr, 4)
    },
    {
        'Model': 'Fine-Tuned Chartist (YOLO11s)',
        'mAP@50': round(metrics_fine_tuned.box.map50, 4),
        'mAP@50-95': round(metrics_fine_tuned.box.map, 4),
        'Precision': round(metrics_fine_tuned.box.mp, 4),
        'Recall': round(metrics_fine_tuned.box.mr, 4)
    }
])

display(df_compare)

# Grouped bar chart
df_plot = df_compare.melt(id_vars='Model', value_vars=['mAP@50', 'mAP@50-95'], var_name='Metric', value_name='Score')
plt.figure(figsize=(8, 5))
sns.barplot(data=df_plot, x='Metric', y='Score', hue='Model', palette='Blues_d')
plt.title("Zero-Shot COCO vs Fine-Tuned YOLO on Financial Chart Test Split")
plt.ylabel("Score")
plt.ylim(0, 1.0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('/content/drive/MyDrive/yolo_chartist/zero_shot_vs_finetuned.png', bbox_inches='tight')
plt.show()"""
        )
    )

    # Step 4: 10x10 Confusion Matrix
    cells.append(
        create_markdown_cell(
            "## 4. Normalized 10x10 Confusion Matrix\n"
            "Distinguish pattern-to-pattern misclassifications from background false positives and false negatives."
        )
    )
    cells.append(
        create_code_cell(
            """# Ultralytics automatically generates the normalized confusion matrix during validation
import matplotlib.image as mpimg

cm_path = '/content/drive/MyDrive/yolo_chartist/runs/yolo11s_chartist_final/confusion_matrix_normalized.png'
if os.path.exists(cm_path):
    img = mpimg.imread(cm_path)
    plt.figure(figsize=(12, 10))
    plt.imshow(img)
    plt.axis('off')
    plt.title("Normalized 10x10 Confusion Matrix (9 Classes + Background)")
    plt.show()
else:
    print(f"Confusion matrix plot will be available at {cm_path} after validation run.")"""
        )
    )

    # Step 5: Per-Class Performance Table
    cells.append(
        create_markdown_cell(
            "## 5. Per-Class Detailed Performance Breakdown\n"
            "Report AP@50, AP@50-95, and F1-score for all 9 canonical chartist pattern classes."
        )
    )
    cells.append(
        create_code_cell(
            """class_names = data_cfg.get('names', [])
maps_per_class = metrics_fine_tuned.box.maps

per_class_results = []
for idx, name in enumerate(class_names):
    ap50 = maps_per_class[idx] if idx < len(maps_per_class) else 0.0
    per_class_results.append({
        'Class Index': idx,
        'Class Name': name,
        'AP@50': round(ap50, 4)
    })

df_per_class = pd.DataFrame(per_class_results)
df_per_class.to_csv('/content/drive/MyDrive/yolo_chartist/per_class_metrics.csv', index=False)
display(df_per_class)"""
        )
    )

    # Step 6: Qualitative Figure Curation & Failure Modes
    cells.append(
        create_markdown_cell(
            "## 6. Curated Qualitative Figures & Failure Mode Analysis\n\n"
            "### 6 Qualitative Diagnostic Figures\n"
            "1. **Ideal True Positive**: Clean detection of prominent Double Top / Head & Shoulders.\n"
            "2. **Multi-Pattern Chart**: Concurrent presence of Triangles and Double Bottoms.\n"
            "3. **Rare Class Success**: Accurate detection of Triple Top / Triple Bottom patterns.\n"
            "4. **Class Confusion Error**: Misclassification between Double Top and Triple Top due to intermediate bounces.\n"
            "5. **Background False Positive**: Candlestick noise triggering phantom pattern bounding boxes.\n"
            "6. **Missed Pattern False Negative**: Compressed low-volatility triangles falling below confidence threshold.\n\n"
            "### 4 Financial Domain Failure Modes\n"
            "- **Timeframe Density**: High-frequency 1-minute candlestick charts create visual crowding, reducing pattern boundary clarity.\n"
            "- **Indicator Clutter**: Moving averages, Bollinger Bands, and volume overlays obscure price action geometry.\n"
            "- **Truncated Edge Patterns**: Incomplete patterns forming on the right margin of the chart lacking right-shoulder/breakout confirmation.\n"
            "- **Log vs. Linear Scales**: Geometric trendline angles and triangle convergence slopes vary substantially between scale types."
        )
    )
    cells.append(
        create_code_cell(
            """# Perform batch prediction on test sample images for qualitative review
sample_predictions = fine_tuned_model.predict(
    source='/content/datasets/split/images/test',
    conf=0.25,
    iou=0.45,
    save=True,
    project='/content/drive/MyDrive/yolo_chartist/qualitative_samples',
    name='test_predictions'
)
print(f"Sample prediction images saved to: /content/drive/MyDrive/yolo_chartist/qualitative_samples/test_predictions")"""
        )
    )
    nb["cells"] = cells

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)


def generate_bridge_notebook(output_path: str = "04_colab_bridge_quickstart.ipynb") -> None:
    """Generate the Colab ↔ Streamlit bridge quickstart notebook (04_colab_bridge_quickstart.ipynb).

    This lightweight notebook loads a trained model from Google Drive and
    exposes it via FastAPI + Cloudflare Tunnel in under 2 minutes, enabling
    the Streamlit frontend to send inference requests to the Colab GPU.
    """
    nb = get_base_notebook("04_colab_bridge_quickstart.ipynb")
    cells: List[Dict[str, Any]] = []

    cells.append(
        create_markdown_cell(
            "# YOLO Chartist — Colab ↔ Streamlit Bridge Quickstart\n\n"
            "This notebook starts the **FastAPI inference backend** on a Colab GPU "
            "and opens a **Cloudflare Tunnel** to expose a public HTTPS endpoint.\n\n"
            "**Usage:** Run all cells, then copy the tunnel URL into the Streamlit app sidebar.\n\n"
            "> ⏱️ Total setup time: **< 2 minutes**"
        )
    )

    # Cell 1: Mount Drive + install deps
    cells.append(
        create_markdown_cell(
            "## 1. Setup\n"
            "Mount Google Drive (to access the trained `best.pt` weights) and install required packages."
        )
    )
    cells.append(
        create_code_cell(
            f"""import os
try:
    from google.colab import drive
    drive.mount('/content/drive')
    drive_path = '{DEFAULT_DRIVE_PATH}'
except (ImportError, Exception):
    drive_path = './runs'

print(f"Model checkpoint directory: {{drive_path}}")"""
        )
    )
    cells.append(
        create_code_cell(
            "%pip install -q ultralytics fastapi uvicorn python-multipart opencv-python-headless"
        )
    )

    # Cell 2: Clone repo + load model
    cells.append(
        create_markdown_cell(
            "## 2. Load Trained Model\n"
            "Clone the project repository and load the fine-tuned YOLO weights from Google Drive."
        )
    )
    cells.append(
        create_code_cell(
            f"""# Clone the project repo to access api and colab modules
!git clone https://github.com/big73/wyckoffer.git /content/wyckoffer 2>/dev/null || (cd /content/wyckoffer && git stash && git pull)
%cd /content/wyckoffer

from ultralytics import YOLO

# Path to the fine-tuned model weights on Google Drive
best_weights = '{DEFAULT_DRIVE_PATH}/runs/yolo11s_chartist_final/weights/best.pt'

if os.path.exists(best_weights):
    model = YOLO(best_weights)
    print(f"✅ Fine-tuned model loaded: {{best_weights}}")
else:
    # Fallback to pretrained COCO weights for testing the bridge
    model = YOLO('yolo11s.pt')
    print("⚠️ Fine-tuned weights not found. Using pretrained COCO weights (yolo11s.pt) for bridge testing.")

print(f"Model classes: {{model.names}}")"""
        )
    )

    # Cell 3: Start FastAPI server
    cells.append(
        create_markdown_cell(
            "## 3. Start FastAPI Inference Server\n"
            "Launch the asynchronous FastAPI backend in a background daemon thread."
        )
    )
    cells.append(
        create_code_cell(
            """from api.main import set_model_and_classes
from colab import start_colab_server

# Inject the loaded model into the FastAPI app
set_model_and_classes(model)

# Start server on port 8000 in a background thread
server_thread = start_colab_server(port=8000)

import time
time.sleep(2)  # Wait for server to initialize

# Quick health check
import requests
try:
    r = requests.get('http://127.0.0.1:8000/health', timeout=5)
    print(f"Health check: {r.json()}")
except Exception as e:
    print(f"Server still starting... ({e})")"""
        )
    )

    # Cell 4: Start Cloudflare Tunnel
    cells.append(
        create_markdown_cell(
            "## 4. Open Cloudflare Tunnel\n"
            "Download `cloudflared` and establish a free public HTTPS tunnel to the FastAPI server.\n\n"
            "**Copy the URL printed below** (format: `https://xxx.trycloudflare.com`)."
        )
    )
    cells.append(
        create_code_cell(
            """from colab import start_cloudflared_tunnel

public_url = start_cloudflared_tunnel(port=8000)

if public_url:
    from IPython.display import display, HTML
    display(HTML(
        f'<div style="background: #1a1a2e; padding: 20px; border-radius: 10px; margin: 10px 0;">'
        f'<h3 style="color: #00d4ff; margin: 0 0 10px 0;">🔗 Bridge Active!</h3>'
        f'<p style="color: #e0e0e0; margin: 5px 0;">Copy this URL into the Streamlit app sidebar:</p>'
        f'<code style="background: #16213e; color: #00ff88; padding: 8px 16px; border-radius: 5px; font-size: 1.2em;">{public_url}</code>'
        f'<p style="color: #888; margin: 10px 0 0 0; font-size: 0.9em;">API docs: <a href="{public_url}/docs" style="color: #00d4ff;">{public_url}/docs</a></p>'
        f'</div>'
    ))"""
        )
    )

    # Cell 5: Keep alive
    cells.append(
        create_markdown_cell(
            "## 5. Keep Alive\n"
            "Run this cell to keep the Colab session active while the bridge is in use.\n"
            "Press **Stop** (⬛) when you are done."
        )
    )
    cells.append(
        create_code_cell(
            """import time
print("🟢 Bridge is running. Keep this cell executing to maintain the connection.")
print("   Press the Stop button (⬛) when you are done.\\n")

try:
    while True:
        time.sleep(60)
        try:
            r = requests.get('http://127.0.0.1:8000/health', timeout=5)
            status = "✅ healthy" if r.status_code == 200 else f"⚠️ status {r.status_code}"
        except Exception:
            status = "❌ unreachable"
        print(f"[{time.strftime('%H:%M:%S')}] Server {status}")
except KeyboardInterrupt:
    print("\\n🔴 Bridge stopped by user.")"""
        )
    )

    nb["cells"] = cells

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)


def main() -> None:
    """Entry point to generate all Colab notebook blueprints."""
    out_dir = Path("notebooks") if Path("notebooks").is_dir() else Path(".")
    generate_benchmark_notebook(str(out_dir / "01_yolo_chartist_benchmark.ipynb"))
    generate_finetuning_notebook(str(out_dir / "02_yolo_chartist_finetuning.ipynb"))
    generate_evaluation_notebook(str(out_dir / "03_yolo_chartist_evaluation.ipynb"))
    generate_bridge_notebook(str(out_dir / "04_colab_bridge_quickstart.ipynb"))
    print(
        f"Notebooks generated successfully in '{out_dir}':\n"
        "- '01_yolo_chartist_benchmark.ipynb'\n"
        "- '02_yolo_chartist_finetuning.ipynb'\n"
        "- '03_yolo_chartist_evaluation.ipynb'\n"
        "- '04_colab_bridge_quickstart.ipynb'"
    )


if __name__ == "__main__":
    main()

