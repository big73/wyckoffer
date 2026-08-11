# Define the fine-tuning recipe
<!-- wayfinder:grilling | status: closed | assignee: agent -->
<!-- blocked-by: 04-benchmark-protocol, 05-dataset-preprocessing-pipeline -->

## Question

What are the specific fine-tuning hyperparameters and Colab setup for the chosen YOLO model?

- **Colab setup**: which GPU runtime (free T4 vs Pro A100)? How is the dataset mounted (Google Drive, direct download)?
- **Base weights**: start from COCO pretrained weights or from scratch?
- **Frozen layers strategy**: freeze the backbone during early epochs? Unfreeze all for fine-tuning?
- **Hyperparameters**: learning rate (and scheduler), batch size, number of epochs, optimizer (SGD / Adam / AdamW)?
- **Early stopping**: patience and metric to monitor?
- **Checkpoint strategy**: how often to save? Best-only or periodic?
- **Colab session limits**: how to handle the ~12h free-tier limit (Drive checkpointing, resuming)?

**Blocks**: Define evaluation protocol (08)

## Resolution

- **Colab Storage & Workspace**: Google Drive mounted at `/content/drive/MyDrive/yolo_chartist/` for dataset, master `dataset.yaml`, and persistent runs (`runs/detect/train/weights/`).
- **Base Weights & Freezing**: Transfer learning starting from COCO pretrained weights (`yolo11n.pt`/`yolo11s.pt`). Full end-to-end training from epoch 1 (`freeze=0`) with 3 warmup epochs.
- **Hyperparameters**:
  - **Optimizer**: `AdamW` (`lr0=0.001`, `lrf=0.01`, weight decay `0.0005`).
  - **Batch Size & Input**: `batch=16`, 640×640 resolution (T4 FP16 mode).
  - **Scheduler**: Cosine annealing with 3 warmup epochs (`warmup_epochs=3.0`).
- **Epoch Budget & Early Stopping**: 100 epochs max budget for final recipe; early stopping `patience=15` monitored on `val/mAP50-95`.
- **Checkpoints & Resumption**: `save_period=5` (checkpoint to Drive every 5 epochs); one-line resumption script using `YOLO('/content/drive/.../last.pt').train(resume=True)` to handle Colab disconnects seamlessly.
