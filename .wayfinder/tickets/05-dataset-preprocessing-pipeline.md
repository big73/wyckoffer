# Define the dataset preprocessing pipeline
<!-- wayfinder:grilling | status: closed | assignee: agent -->
<!-- blocked-by: 01-dataset-survey, 03-pattern-taxonomy -->

## Question

How should raw public dataset images be prepared for YOLO fine-tuning?

- **Format conversion**: if datasets aren't already in YOLO format, what conversion steps are needed?
- **Dataset merging**: if multiple public datasets are combined, how are class-label conflicts resolved?
- **Train / val / test split**: what ratios? Stratified by class? (Important given likely class imbalance.)
- **Image resolution**: what input resolution to train at — dataset native, or resize to a standard (e.g. 640×640)?
- **Augmentation strategy**: what augmentations are appropriate for chart images (flips, brightness/contrast shifts) vs harmful (arbitrary rotations, which break pattern semantics)?
- **Class imbalance**: how to handle patterns that are rare in the dataset (e.g. Triple Top)?
- **Data validation**: how to catch bad/mislabelled annotations before training?

**Blocks**: Define fine-tuning recipe (06)

## Resolution

- **Dataset Provider & Merging**: Roboflow Universe as primary public dataset source. `merge_datasets.py` script parses source `data.yaml` files, maps dataset-specific labels into the 9-class canonical taxonomy (0–8), and compiles a single master dataset directory with `dataset.yaml`.
- **Splits & Stratification**: 70% Train / 20% Validation / 10% Test using multilabel stratified sampling (`scikit-multilearn` / `iterstrat`) to ensure balanced class distribution across all splits.
- **Image Resolution**: 640×640 pixels with letterboxing (padding) to preserve chart aspect ratios and candlestick geometry without stretching.
- **Augmentations**:
  - **Disabled (Harmful)**: Arbitrary rotation/shear, horizontal flip (reverses temporal flow), vertical flip (inverts price action without label swap).
  - **Enabled (Safe)**: Mosaic (4-grid combination), Brightness & Contrast shifts (light/dark themes), Grayscale/Color jitter (strips color dependence), Scale/Translation (±10%).
- **Validation**: Automated coordinate checking ($x,y,w,h \in [0, 1]$, non-zero area), drop corrupt images, and auto-generate a 50-image annotated sample grid artifact for visual verification.
