import json
from pathlib import Path

def create_markdown_cell(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.split("\n")]
    }

def create_code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.split("\n")]
    }

def get_base_notebook(name):
    return {
        "cells": [],
        "metadata": {
            "colab": {
                "name": name,
                "provenance": []
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }

def get_setup_cells():
    cells = []
    cells.append(create_markdown_cell("## 1. Setup & Authentication\nMount Google Drive to persist models and datasets, and install Ultralytics."))
    cells.append(create_code_cell(
"""from google.colab import drive
import os

# Mount Google Drive
drive.mount('/content/drive')

# Create working directory on Drive
drive_path = '/content/drive/MyDrive/yolo_chartist'
os.makedirs(drive_path, exist_ok=True)
print(f"Working directory setup at: {drive_path}")"""
    ))
    cells.append(create_code_cell("%pip install -U ultralytics pandas"))

    cells.append(create_markdown_cell("## 2. Dataset Preparation\nEnsure the dataset from Seam 1 is placed in your Google Drive and extracted to `/content/datasets`."))
    cells.append(create_code_cell(
"""# Example command to extract dataset if zipped in Drive
# !unzip -q /content/drive/MyDrive/yolo_chartist/dataset.zip -d /content/datasets/

import yaml

# Path to the dataset config file
data_yaml_path = '/content/datasets/split/data.yaml'

with open(data_yaml_path, 'r') as f:
    data_cfg = yaml.safe_load(f)

print(f"Dataset configuration:\\n{data_cfg}")"""
    ))
    return cells

def generate_benchmark_notebook():
    nb = get_base_notebook("01_yolo_chartist_benchmark.ipynb")
    cells = []
    cells.append(create_markdown_cell("# YOLO Chartist - Phase 1: Multi-Axis Benchmark Protocol\n\nThis notebook runs the 50-epoch benchmarking across multiple YOLO variants (v8-v12)."))
    cells.extend(get_setup_cells())
    
    cells.append(create_markdown_cell("## 3. Benchmark Loop\nBenchmark models across v8-v12 (nano/small) + YOLO11m for 50 epochs each."))
    cells.append(create_code_cell(
"""from ultralytics import YOLO
import pandas as pd
import time

models_to_benchmark = [
    'yolov8n.pt', 'yolov8s.pt',
    'yolov9n.pt', 'yolov9s.pt',
    'yolov10n.pt', 'yolov10s.pt',
    'yolo11n.pt', 'yolo11s.pt', 'yolo11m.pt',
    'yolo12n.pt', 'yolo12s.pt'
]

benchmark_results = []

for model_name in models_to_benchmark:
    print(f"\\n{'='*50}\\nStarting benchmark for {model_name}\\n{'='*50}\\n")
    
    model = YOLO(model_name)
    start_time = time.time()
    
    # Train for 50 epochs (benchmark mode)
    results = model.train(
        data=data_yaml_path,
        epochs=50,
        imgsz=640,
        batch=16,
        project='/content/drive/MyDrive/yolo_chartist/benchmark_runs',
        name=model_name.replace('.pt', ''),
        device=0,
        amp=True,
        cache=True
    )
    
    train_time = time.time() - start_time
    
    # Validate to get metrics
    val_results = model.val()
    map50_95 = val_results.box.map
    map50 = val_results.box.map50
    speed_inference = sum(val_results.speed.values()) # total ms per image
    
    benchmark_results.append({
        'Model': model_name,
        'mAP@50-95': map50_95,
        'mAP@50': map50,
        'Inference Speed (ms)': speed_inference,
        'Training Time (s)': train_time
    })

# Display and save results
df_benchmark = pd.DataFrame(benchmark_results)
df_benchmark.to_csv('/content/drive/MyDrive/yolo_chartist/benchmark_results.csv', index=False)
display(df_benchmark)"""
    ))
    nb["cells"] = cells
    
    with open("01_yolo_chartist_benchmark.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

def generate_finetuning_notebook():
    nb = get_base_notebook("02_yolo_chartist_finetuning.ipynb")
    cells = []
    cells.append(create_markdown_cell("# YOLO Chartist - Phase 2: Final Fine-Tuning Recipe\n\nThis notebook implements the optimal fine-tuning recipe for the final model (e.g., YOLO11s)."))
    cells.extend(get_setup_cells())
    
    cells.append(create_markdown_cell("## 3. Final Fine-Tuning Recipe\nTrain the optimal model using AdamW, Cosine LR, and `save_period=5` for 100 epochs."))
    cells.append(create_code_cell(
"""from ultralytics import YOLO

# Select the best model from the benchmark
final_model = YOLO('yolo11s.pt')

# Execute final fine-tuning recipe
final_results = final_model.train(
    data=data_yaml_path,
    epochs=100,           # 100 max epochs
    patience=15,          # Early stopping patience
    batch=16,             # Batch size 16
    imgsz=640,            # 640x640 resolution
    optimizer='AdamW',    # AdamW optimizer
    lr0=0.001,            # Initial learning rate
    lrf=0.01,             # Final learning rate fraction
    weight_decay=0.0005,  # Weight decay
    cos_lr=True,          # Cosine annealing scheduler
    warmup_epochs=3.0,    # 3 warmup epochs
    freeze=0,             # Full end-to-end training
    save_period=5,        # Save checkpoint to Drive every 5 epochs
    project='/content/drive/MyDrive/yolo_chartist/runs',
    name='yolo11s_chartist_final',
    device=0
)"""
    ))
    
    cells.append(create_markdown_cell("## 4. Training Resumption\nIf Colab disconnects, resume training seamlessly from the last saved checkpoint."))
    cells.append(create_code_cell(
"""# Uncomment to use:
# resume_model = YOLO('/content/drive/MyDrive/yolo_chartist/runs/yolo11s_chartist_final/weights/last.pt')
# resume_model.train(resume=True)
print("Resumption code available.")"""
    ))
    nb["cells"] = cells
    
    with open("02_yolo_chartist_finetuning.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

def main():
    generate_benchmark_notebook()
    generate_finetuning_notebook()
    print("Notebooks generated successfully: '01_yolo_chartist_benchmark.ipynb' and '02_yolo_chartist_finetuning.ipynb'")

if __name__ == "__main__":
    main()
