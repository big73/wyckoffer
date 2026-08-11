# Survey YOLO variants and versions for fine-tuning candidates
<!-- wayfinder:research | status: open | assignee: - -->

## Question

What YOLO variants exist across versions v8 through v12 (Ultralytics family), and what are their documented specs?

For each version × variant (nano, small, medium, large, xlarge where applicable):
- Parameter count (model size in MB / params)
- mAP on COCO val2017 (standard baseline)
- Inference speed (ms on T4 or equivalent — Colab-relevant hardware)
- Training memory footprint (relevant to Colab free tier GPU RAM)
- API compatibility (does Ultralytics YOLO() class cover all versions uniformly?)
- Any known constraints for fine-tuning on custom small datasets

Also note: which versions are pip-installable as of mid-2026 and actively maintained.

**Blocks**: Define benchmark protocol (04)

## Resolution
<!-- status: closed -->

**Answer**: All YOLO versions v8–v12 are available under the unified `ultralytics` package with a consistent API. Key findings:
- Nano and Small variants of all versions are Colab free-tier (T4) feasible.
- **YOLO11n/11s** are the recommended starting point: best accuracy/speed/stability trade-off, richest fine-tuning ecosystem.
- **YOLOv12** achieves highest raw mAP but is attention-based, memory-hungry, and training-unstable on small datasets — warrants inclusion in benchmark for completeness but unlikely to win.
- **Benchmark scope**: v8n/s, v9t/s, v10n/s, YOLO11n/s, v12n/s (10 model runs total).
- Medium+ variants excluded from Colab benchmark due to VRAM risk.

**Research artefact**: `.wayfinder/research/02-yolo-variants-survey-findings.md`
