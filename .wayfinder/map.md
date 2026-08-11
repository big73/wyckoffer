# YOLO Chartist Pattern Detection — Wayfinding Map
<!-- wayfinder:map -->

## Destination

A comprehensive **written spec** for a YOLO fine-tuning pipeline specialised in detecting **13 chartist patterns** — covering dataset sourcing, multi-axis benchmark protocol (speed / model-size / training-time vs accuracy across YOLO variants and versions), fine-tuning recipe, evaluation protocol, and Streamlit app architecture. Educational deliverable for Alyra course content.

## Notes

**Domain**: Computer vision · financial chart pattern recognition · Alyra course content.
**Skills to consult each session**: `/grilling`, `/domain-modeling`.

**Standing preferences**:
- **8 patterns in scope** (revised after dataset survey revealed the remaining 5 have no public bounding-box datasets): Double Bottom, Double Top, Head & Shoulders, Triple Bottom, Triple Top, Ascending Triangle, Descending Triangle, Symmetrical Triangle.
- **Public datasets only** (Roboflow, Kaggle, HuggingFace). No manual annotation.
- **YOLO version family**: benchmark-driven — no prior preference; v8 through v12 are all candidates. Final choice justified by the multi-axis benchmark table.
- **Instrument/timeframe**: instrument-agnostic; let the dataset survey drive what's actually available.
- **Benchmark axes**: speed vs mAP · model size vs mAP · training time vs mAP — full comparison table across variants (nano → xlarge) and versions.
- **Streamlit app**: upload a chart image → bounding box overlay with pattern labels + confidence scores. No live market data.
- **Tech stack**: Google Colab (GPU runtime) · Streamlit · ngrok or equivalent tunnel for the Colab API.
- **Destination is the spec**, not an executed pipeline.

## Decisions so far

- [Survey public datasets for chartist patterns](tickets/01-dataset-survey.md) — No single dataset covers all 8 patterns; merge Roboflow CC BY 4.0 datasets; synthetic generation needed for Flags/Pennants/Wedges (ruled out of scope).
- [Survey YOLO variants and versions](tickets/02-yolo-variants-survey.md) — All v8–v12 via unified `ultralytics` API; benchmark scope = nano+small across 5 versions (10 runs); YOLO11n/s is expected sweet spot.
- [Define chartist pattern taxonomy](tickets/03-pattern-taxonomy.md) — Full-extent boxes; single dominant label with H&S > Triple > Double > Triangle precedence; partial patterns excluded; no negative class; 9 canonical classes (H&S splits into top/bottom variant).
- [Define the benchmark protocol](tickets/04-benchmark-protocol.md) — 11 runs (nano + small across v8–v12 + 1 bonus YOLO11m scaling anchor); Colab T4 fp16; 50 epochs; 4 axes (mAP@50/50-95, latency/FPS, size/params, wall-clock time); zero-shot COCO baseline.
- [Define the dataset preprocessing pipeline](tickets/05-dataset-preprocessing-pipeline.md) — Roboflow Universe source; 70/20/10 multilabel stratified splits; 640x640 letterboxed; chart-safe augmentations (Mosaic, brightness, jitter; no flips/rotations); automated coordinate validation & 50-image verification grid artifact.
- [Define the fine-tuning recipe](tickets/06-finetuning-recipe.md) — Colab Drive mount; COCO pretrained weights; end-to-end `freeze=0` with 3 warmup epochs; AdamW (`lr0=0.001`, batch 16, Cosine LR); 100 max epochs, patience=15 on `val/mAP50-95`; `save_period=5` & `resume=True` script.
- [Design the Streamlit app architecture](tickets/07-streamlit-app-architecture.md) — FastAPI on Colab (`POST /predict`); `cloudflared` tunnel; Streamlit Community Cloud hosting; 2-column layout (Original vs Overlay); confidence/IoU sliders; offline demo mode fallback.
- [Define the evaluation protocol](tickets/08-evaluation-protocol.md) — 10% held-out test split; mAP@50/50-95 & per-class AP curves; COCO zero-shot comparison baseline; 10x10 normalized confusion matrix; 6 visual sample figures; 4 failure modes analysis.

## Not yet specified

- How the spec structures itself as course content: narrative arc, student exercises, checkpoint moments — shape emerges once benchmark and preprocessing tickets close.
- Whether the spec includes reproducibility artifacts (requirements.txt, Colab notebook skeleton) — likely yes, scope TBD.

## Out of scope

- **Bullish Flag, Bearish Flag, Bullish Pennant, Bearish Pennant, Wedges** — no usable public bounding-box datasets exist; synthetic generation was considered and ruled out to keep the pipeline public-data-only. May be a future extension.
- Actual model training and evaluation execution (the spec is the destination, not the trained model).
- Real-time or live market data integration in the Streamlit app.
- Production cloud deployment beyond Colab + ngrok demo.
- Custom dataset creation / manual annotation from scratch.
