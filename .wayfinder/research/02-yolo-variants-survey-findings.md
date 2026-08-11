# YOLO Variants Survey (v8 through v12)
<!-- wayfinder:research | related_ticket: 02 -->

## 1. Overview of Supported Versions (Mid-2026)

All versions from YOLOv8 through YOLOv12 are **integrated into the main `ultralytics` Python package**. As of mid-2026:
- **YOLO11**: Positioned as the primary, most stable production model with state-of-the-art accuracy/speed trade-offs and robust ecosystem support.
- **YOLOv12**: Officially supported within `ultralytics` but considered an attention-centric research model. It provides excellent accuracy but suffers from training instability, higher memory footprints, and slower CPU throughput compared to YOLO11.
- **YOLOv8, v9, v10**: Actively maintained as legacy baselines within the library, though YOLO11 is recommended for new projects.

**Installation & API:**
```bash
pip install ultralytics
```
```python
# The API is completely uniform across versions:
from ultralytics import YOLO
model = YOLO('yolov8n.pt')  # works
model = YOLO('yolo11n.pt')  # works
model = YOLO('yolov12n.pt') # works
```

## 2. Model Specifications

### YOLOv8
| Variant | Params (M) | Size (MB) | mAP@50-95 (COCO val) | Speed T4 (ms) | Training VRAM (batch 16) |
|---------|------------|-----------|----------------------|---------------|--------------------------|
| v8n     | 3.2        | ~6        | 37.3                 | ~1.0–1.5      | ~2–3 GB                  |
| v8s     | 11.2       | ~22       | 44.9                 | ~2.0–2.5      | ~4–5 GB                  |

### YOLOv9
| Variant | Params (M) | Size (MB) | mAP@50-95 (COCO val) | Speed T4 (ms) | Training VRAM (batch 16) |
|---------|------------|-----------|----------------------|---------------|--------------------------|
| v9t     | 2.0        | ~4        | 38.3                 | ~1.2          | ~2 GB                    |
| v9s     | 7.1        | ~14       | 46.8                 | ~2.2          | ~4 GB                    |

### YOLOv10 (NMS-free)
| Variant | Params (M) | Size (MB) | mAP@50-95 (COCO val) | Speed T4 (ms) | Training VRAM (batch 16) |
|---------|------------|-----------|----------------------|---------------|--------------------------|
| v10n    | 2.3        | ~5        | 39.5                 | ~1.5          | ~2.5 GB                  |
| v10s    | 7.2        | ~15       | 46.7                 | ~2.4          | ~4 GB                    |

### YOLO11
| Variant | Params (M) | Size (MB) | mAP@50-95 (COCO val) | Speed T4 (ms) | Training VRAM (batch 16) |
|---------|------------|-----------|----------------------|---------------|--------------------------|
| 11n     | 2.6        | ~5.5      | 39.5                 | 1.5           | ~2.5 GB                  |
| 11s     | 9.4        | ~19       | 47.0                 | 2.5           | ~4.5 GB                  |

### YOLOv12 (Attention-centric)
| Variant | Params (M) | Size (MB) | mAP@50-95 (COCO val) | Speed T4 (ms) | Training VRAM (batch 16) |
|---------|------------|-----------|----------------------|---------------|--------------------------|
| v12n    | ~2.6       | ~6        | 40.6                 | ~2.0+         | ~3–4 GB*                 |
| v12s    | ~9.2       | ~19       | 48.0                 | ~3.5+         | ~6–7 GB*                 |

*YOLOv12 uses Area Attention — significantly higher training VRAM than CNN-based models.*

Medium, Large, XL variants (all families): ~20M–60M params, 52–55% mAP, require 8–15+ GB VRAM for training — risky for Colab free tier.

## 3. Colab Free Tier Feasibility & Fine-tuning Notes

**Constraints**: T4 GPU (~15 GB VRAM), ~12 h max session.

- **Nano & Small** across all versions: highly feasible. Fit in 15 GB VRAM at batch 16–32; typical training time 1–4 h on < 5000 images.
- **YOLOv12 caution**: attention mechanisms consume more VRAM; may need FlashAttention or reduced batch size to avoid OOM.
- **Medium/Large**: require batch size 4–8 and Drive checkpointing. Not recommended for rapid iteration.

**Known issues for small custom datasets (< 5000 images):**
- Overfitting risk on larger models (YOLO11m+, YOLOv12s+); Ultralytics default augmentation (mosaic, mixup) helps.
- YOLOv12 harder to stabilise during fine-tuning on small datasets vs CNN-based YOLO11.
- **Sweet spot recommendation**: **YOLO11n or YOLO11s** — best efficiency, stability, and community fine-tuning support.
