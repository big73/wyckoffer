# YOLO Chartist Pattern Detection — Technical Specification

## Problem Statement

Alyra students, AI developers, and financial analysts currently lack an educational, end-to-end specification and pipeline for fine-tuning modern YOLO object detection models to detect technical chartist patterns. Standard off-the-shelf YOLO models (trained on general object datasets like COCO) have zero domain-specific knowledge of financial chart geometries (candlesticks, support/resistance trendlines, peaks, and troughs). Furthermore, practitioners lack a rigorous benchmark comparing speed, model size, and accuracy trade-offs across YOLO versions (v8 through v12) and model variants (nano, small, medium).

## Solution

A comprehensive, educational specification for an end-to-end YOLO fine-tuning and evaluation pipeline specialized in detecting 8 core chartist patterns (split into 9 canonical classes). The pipeline includes:

- Public dataset acquisition from Roboflow Universe and class remapping into a 70/20/10 multilabel stratified dataset split.
- A 4-axis benchmark protocol evaluating 11 model configurations (Nano and Small across YOLO v8, v9, v10, v11, and v12, plus 1 bonus YOLO11m model-scaling anchor) on Google Colab T4 GPU hardware.
- A complete fine-tuning recipe using the AdamW optimizer, Cosine annealing scheduler, and persistent Google Drive checkpointing to survive Colab free tier session limits.
- An interactive Streamlit demo application hosted on Streamlit Community Cloud connecting via Cloudflare Tunnel (`cloudflared`) to a FastAPI model endpoint running on Colab, featuring a fallback Offline Demo Mode.
- A rigorous evaluation protocol reporting global and per-class mAP@50/50-95, a zero-shot COCO comparison baseline, a 10×10 normalized confusion matrix, 6 curated qualitative visual figures, and a failure mode analysis.

## User Stories

1. As an Alyra student, I want a clear explanation of why zero-shot COCO YOLO models fail on chart patterns, so that I understand the rationale for transfer learning and fine-tuning.
2. As an Alyra instructor, I want an end-to-end reproducible spec and notebook structure running on free Google Colab T4 GPUs, so that all students can complete the lab exercises without incurring cloud costs.
3. As a computer vision developer, I want a multi-axis benchmark comparing YOLO v8, v9, v10, v11, and v12 across Nano and Small sizes, so that I can select the optimal speed vs. accuracy model for my deployment constraints.
4. As an AI researcher, I want a bonus comparison run with a Medium-sized model (YOLO11m), so that I can observe the empirical point where model capacity begins to overfit on specialized financial chart datasets.
5. As a data engineer, I want an automated preprocessing script (`merge_datasets.py`) that downloads Roboflow Universe datasets and remaps disparate class labels to a unified 9-class canonical taxonomy, so that dataset merging is fully deterministic and reproducible.
6. As a machine learning practitioner, I want multilabel stratified train/val/test splits (70/20/10), so that rare pattern classes (like Triple Top and Triple Bottom) are represented proportionally across all splits.
7. As a data quality engineer, I want automated validation checks for coordinate bounds ($x,y,w,h \in [0, 1]$) and non-zero box area, so that corrupt annotations do not pollute training.
8. As a student inspecting dataset quality, I want an automatically generated 50-image annotated sample grid artifact, so that I can visually verify label accuracy and bounding box alignments before initiating model training.
9. As a computer vision engineer, I want chart-safe data augmentations (Mosaic, brightness, contrast, color jitter, scaling) while strictly disabling harmful augmentations (flips, arbitrary rotations), so that chart geometry and temporal time flow are preserved.
10. As a Colab user on the free tier, I want model checkpoints saved directly to mounted Google Drive every 5 epochs, so that my training progress is preserved if the Colab GPU runtime disconnects.
11. As a Colab user, I want a simple one-line resumption script (`YOLO('.../last.pt').train(resume=True)`), so that I can seamlessly resume training from the last saved checkpoint after a runtime disconnection.
12. As a backend developer, I want an asynchronous FastAPI server running in a Colab background thread exposing a `POST /predict` endpoint, so that inference requests can be served via HTTP.
13. As a web developer, I want a `cloudflared` (Cloudflare Tunnel) integration running in Colab without requiring account credentials, so that a public HTTPS endpoint is exposed for the Streamlit app.
14. As a Streamlit app user, I want an interactive sidebar where I can input the active Colab tunnel URL and adjust confidence and IoU NMS thresholds, so that I can control detection sensitivity in real time.
15. As an app user, I want a side-by-side 2-column view displaying the original uploaded chart next to the annotated detection overlay with color-coded bounding boxes, so that I can visually verify pattern detections.
16. As a student testing the Streamlit app when Colab is offline, I want an "Offline Demo Mode" toggle that loads pre-computed detection samples, so that I can grade and evaluate the user interface without active GPU runtimes.
17. As an evaluator, I want a normalized 10×10 confusion matrix distinguishing class-to-class misclassifications from background false positives, so that I can diagnose specific model weaknesses.
18. As a course curriculum designer, I want 6 curated qualitative visual sample figures highlighting ideal detections, multi-pattern charts, rare class successes, class confusion errors, background false positives, and missed patterns, so that students can visually analyze model behavior.
19. As a financial domain expert, I want a dedicated failure mode analysis section documenting real-world edge cases (dense timeframes, indicator clutter, truncated edge patterns, log vs. linear price scales), so that students understand the practical boundaries of object detection in trading applications.

## Implementation Decisions

### 1. Scope & Taxonomy

- **8 Chartist Patterns**: Double Bottom, Double Top, Head & Shoulders, Triple Bottom, Triple Top, Ascending Triangle, Descending Triangle, Symmetrical Triangle.
- **9 Canonical Classes**: Head & Shoulders is split into top and bottom variants (`head_and_shoulders`, `inverse_head_and_shoulders`, `double_top`, `double_bottom`, `triple_top`, `triple_bottom`, `ascending_triangle`, `descending_triangle`, `symmetrical_triangle`).
- **Bounding Box Strategy**: Full-extent boxes encompassing the entire pattern. Single dominant label with precedence rule: Head & Shoulders > Triple > Double > Triangle. Partial patterns excluded.

### 2. Multi-Axis Benchmark Protocol

- **Model Scope**: 10 primary benchmark runs comparing Nano (`n`) and Small (`s`) variants across 5 YOLO versions (v8, v9, v10, v11, v12) + 1 bonus scaling anchor run (`YOLO11m`) to evaluate model capacity vs. overfitting trade-offs (11 runs total).
- **Hardware Target**: Google Colab Free Tier (Tesla T4 GPU, 15GB VRAM, FP16 mode).
- **Benchmark Axes & Metrics**: Accuracy (mAP@50, mAP@50-95), Speed (GPU latency ms/img at batch=1, FPS), Size (params M, model size MB), Training Cost (wall-clock time for 50 epochs on T4).
- **Baseline**: Zero-shot COCO pretrained weights evaluated directly on the financial chart test split.

### 3. Preprocessing & Data Pipeline

- **Sourcing**: Roboflow Universe (CC BY 4.0 public datasets). `merge_datasets.py` parses `data.yaml` and `.txt` files, remapping string labels to class indices 0–8.
- **Splits**: 70% Train / 20% Validation / 10% Test using multilabel stratified sampling (`scikit-multilearn` / `iterstrat`).
- **Resolution**: 640×640 pixels with letterboxing (aspect-ratio preserving padding).
- **Augmentation Strategy**:
  - *Disabled (Harmful)*: Arbitrary rotation/shear, horizontal flip (reverses time flow), vertical flip (inverts price without label swap).
  - *Enabled (Safe)*: Mosaic (4-grid combination), Brightness & Contrast shifts (theme variations), Grayscale/Color jitter, Scale/Translation ($\pm 10\%$).
- **Data Validation**: Automated check enforcing $x,y,w,h \in [0, 1]$ and $w,h > 0$, dropping corrupt images, and auto-generating a 50-image annotated sample grid artifact.

### 4. Fine-Tuning Recipe

- **Colab Setup**: Google Drive mounted at `/content/drive/MyDrive/yolo_chartist/` for dataset and persistent training outputs (`runs/detect/train/weights/`).
- **Base Weights & Freezing**: Transfer learning from COCO pretrained weights (`yolo11n.pt`/`yolo11s.pt`). Full end-to-end training from epoch 1 (`freeze=0`) with 3 warmup epochs.
- **Hyperparameters**: Optimizer `AdamW` (`lr0=0.001`, `lrf=0.01`, weight decay `0.0005`), `batch=16`, Cosine LR scheduler, 100 max epochs (`patience=15` on `val/mAP50-95`).
- **Resumption**: `save_period=5` to Google Drive; one-line resumption script `YOLO('/content/drive/.../last.pt').train(resume=True)` to handle Colab disconnects.

### 5. Streamlit Demo App Architecture

- **Colab Backend**: Asynchronous FastAPI + `uvicorn` backend exposing `POST /predict` (multipart image upload + `conf_threshold`/`iou_threshold`) returning JSON payload (`inference_time_ms`, `detections` array, `annotated_image_base64`).
- **Tunneling**: `cloudflared` (Cloudflare Tunnel) exposing public HTTPS URL (`https://*.trycloudflare.com`).
- **Frontend UI**: Hosted on Streamlit Community Cloud (linked to GitHub repo). Sidebar controls (API URL input, confidence slider 0.10–0.90, IoU slider 0.10–0.90, color-coded class legend). Main area 2-column view (Original Chart vs Detection Overlay) and Detection Summary Table.
- **Offline Demo Mode**: `GET /health` connectivity check with error banner + toggleable offline demo mode loading pre-computed sample detections from `samples/`.

### 6. Evaluation Protocol

- **Metrics**: Global mAP@50/50-95, Precision, Recall, F1-score, per-class AP@50, PR curves, F1-Confidence curves, Loss curves over 100 epochs.
- **Baseline Comparison**: Side-by-side comparison table and grouped bar chart (COCO zero-shot ~0% mAP vs. fine-tuned YOLO).
- **Confusion Matrix**: Normalized 10×10 confusion matrix (9 pattern classes + 1 background class).
- **Visual Figures**: 6 curated qualitative figures (Ideal True Positive, Multi-pattern chart, Rare class success, Class confusion error, Background false positive, Missed pattern false negative).
- **Failure Mode Analysis**: 4 documented failure modes (Timeframe density, Technical indicator clutter, Truncated edge patterns, Log vs. Linear price scales).

## Testing Decisions

### Seam 1: Preprocessing & Data Pipeline Seam (`merge_datasets.py`)

- **Focus**: Validate string-to-index class remapping, 70/20/10 stratified split ratio enforcement, 640×640 letterbox aspect-ratio preservation, coordinate bounds rejection ($x,y,w,h \notin [0, 1]$), and 50-image verification grid artifact generation.

### Seam 2: Model Training & Inference Seam (`YOLO` Ultralytics API + Colab)

- **Focus**: Validate Ultralytics PyTorch training invocation, metric logging (`results.csv`), model checkpoint saving (`best.pt`, `last.pt`), and batch inference output format on held-out test split.

### Seam 3: API & Streamlit UI Seam (`POST /predict` & Streamlit app)

- **Focus**: Validate FastAPI `POST /predict` endpoint (multipart payload handling, JSON schema compliance, base64 image rendering), `GET /health` connectivity check, and Streamlit Offline Demo Mode fallback rendering.

## Out of Scope

- Bullish Flag, Bearish Flag, Bullish Pennant, Bearish Pennant, and Wedges (ruled out due to lack of public annotated bounding-box datasets; synthetic generation ruled out).
- Manual dataset annotation or custom chart image creation from scratch.
- Real-time or live market data streaming (WebSocket feeds, broker API integrations).
- Execution of actual model training runs (the technical specification and notebook blueprint are the destination).
- Enterprise production cloud infrastructure beyond Colab GPU and Streamlit Community Cloud.

## Further Notes

- The specification serves as an educational deliverable for Alyra course modules in computer vision and financial machine learning.
- The pipeline architecture guarantees complete student reproducibility using 100% free-tier cloud tooling (Google Colab T4, Roboflow Universe public datasets, Streamlit Community Cloud, Cloudflare Tunnel).
