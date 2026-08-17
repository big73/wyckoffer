"""Colab Notebook Blueprint Generator for YOLO Chartist Pattern Detection.

This module automates the generation of reproducible Google Colab Jupyter Notebooks
for benchmarking (Phase 1) and fine-tuning (Phase 2) of YOLO models on chartist datasets.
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


def get_setup_cells() -> List[Dict[str, Any]]:
    """Generate boilerplate setup cells for Drive mounting, package installation, and dataset extraction."""
    cells: List[Dict[str, Any]] = []
    cells.append(
        create_markdown_cell(
            "## 1. Setup & Environment Authentication\n"
            "Mount Google Drive to persist models and benchmark logs, and install Ultralytics."
        )
    )
    cells.append(
        create_code_cell(
            f"""from google.colab import drive
import os

# Mount Google Drive
drive.mount('/content/drive')

# Create persistent working directory on Drive
drive_path = '{DEFAULT_DRIVE_PATH}'
os.makedirs(drive_path, exist_ok=True)
print(f"Persistent working directory: {{drive_path}}")"""
        )
    )
    cells.append(create_code_cell("%pip install -U ultralytics pandas pyyaml"))

    cells.append(
        create_markdown_cell(
            "## 2. Dataset Preparation\n"
            "Extract the 70/20/10 multilabel stratified dataset from Google Drive to local Colab storage."
        )
    )
    cells.append(
        create_code_cell(
            f"""# Extract dataset if zipped on Drive
# !unzip -q /content/drive/MyDrive/yolo_chartist/dataset.zip -d /content/datasets/

import yaml
from pathlib import Path

# Path to the dataset config file
data_yaml_path = '{DEFAULT_DATASET_YAML}'

if Path(data_yaml_path).exists():
    with open(data_yaml_path, 'r', encoding='utf-8') as f:
        data_cfg = yaml.safe_load(f)
    print(f"Dataset classes ({{len(data_cfg.get('names', []))}} classes):\\n{{data_cfg.get('names')}}")
else:
    print(f"Warning: {{data_yaml_path}} not found. Ensure dataset extraction is complete.")"""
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
    'yolov9n.pt', 'yolov9s.pt',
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
    nb["cells"] = cells

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)


def main() -> None:
    """Entry point to generate all Colab notebook blueprints."""
    generate_benchmark_notebook()
    generate_finetuning_notebook()
    print("Notebooks generated successfully: '01_yolo_chartist_benchmark.ipynb' and '02_yolo_chartist_finetuning.ipynb'")


if __name__ == "__main__":
    main()
