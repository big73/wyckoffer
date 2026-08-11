# Define the benchmark protocol
<!-- wayfinder:grilling | status: closed | assignee: agent -->
<!-- blocked-by: 01-dataset-survey, 02-yolo-variants-survey -->

## Question

Exactly how will the multi-axis benchmark be run to justify the YOLO version and variant choice?

- Which YOLO versions (v8 / v9 / v10 / v11 / v12) and which variants (nano, small, medium, large) enter the benchmark?
- What hardware is the benchmark run on (Colab free T4, Colab Pro A100)?
- What metrics are measured on each axis?
  - **Accuracy axis**: mAP@50, mAP@50-95 on the test split
  - **Speed axis**: inference latency (ms/image), throughput (FPS)
  - **Size axis**: model file size (MB), parameter count (M)
  - **Training axis**: wall-clock training time to convergence (or fixed epoch count)
- What is the test set for the accuracy axis — a held-out split of the public dataset(s)?
- What constitutes "zero-shot baseline" for each model (pretrained on COCO, no fine-tuning)?
- How is "best trade-off" formally defined — is there a scoring function, or is it a qualitative table the reader interprets?
- How many epochs are used for the "fine-tuned" runs in the benchmark (enough to compare, not necessarily optimal)?

**Blocks**: Define fine-tuning recipe (06), Design Streamlit app architecture (07)

## Resolution

- **Model Scope**: 10 primary benchmark runs comparing Nano (`n`) and Small (`s`) variants across 5 YOLO versions (v8, v9, v10, v11, v12) + 1 bonus scaling anchor run (YOLO11m) to demonstrate model capacity vs overfitting trade-offs in course content (11 runs total).
- **Hardware Target**: Google Colab Free Tier (Tesla T4 GPU, 15GB VRAM, fp16 mode).
- **Benchmark Axes & Metrics**:
  - **Accuracy**: mAP@50 and mAP@50-95 on the held-out test split.
  - **Speed**: GPU inference latency (ms/img, batch_size=1, fp16) and throughput (FPS).
  - **Size**: Parameter count (M) and `.pt` model file size (MB).
  - **Training Cost**: Wall-clock training time (minutes for 50 epochs on T4).
- **Baseline**: Zero-shot COCO pretrained weights evaluated directly on the financial chart test split.
- **Epoch Budget**: Fixed 50 epochs per model run.
- **Trade-off Evaluation**: Presented as an 11-row comparison table with highlighted Pareto-optimal models (mAP vs speed vs size) justifying the final model choice (expected YOLO11n/s).
