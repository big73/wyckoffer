# Define the evaluation protocol
<!-- wayfinder:grilling | status: closed | assignee: agent -->
<!-- blocked-by: 03-pattern-taxonomy, 06-finetuning-recipe -->

## Question

How is the fine-tuned model formally evaluated and compared against the baseline in the spec?

- **Test set**: same held-out split as the benchmark, or a separate evaluation set?
- **Metrics reported**: mAP@50, mAP@50-95, per-class AP, precision/recall curve?
- **Baseline comparison**: zero-shot COCO-pretrained YOLO vs fine-tuned — presented as a table? Chart?
- **Confusion matrix**: reported per class? How are false positives characterised (wrong pattern class vs background)?
- **Qualitative examples**: how many visual examples (image + predicted boxes) are included in the spec? What cases to show (true positive, false positive, missed pattern)?
- **Failure mode analysis**: does the spec call for a section on known failure modes (ambiguous patterns, partial patterns, unusual chart styles)?

**Blocks**: *(none — terminal ticket)*

## Resolution

- **Evaluation Dataset Split**: 10% held-out test split created during dataset preprocessing (ticket 05) used consistently across zero-shot baseline, benchmark runs, and final fine-tuned model.
- **Quantitative Metrics & Curves**: Global mAP@50, mAP@50-95, overall Precision/Recall/F1, and per-class AP@50 for all 9 canonical classes; class-wise Precision-Recall (PR) curves, F1-Confidence curves, and train/val Loss curves over 100 epochs.
- **Baseline Comparison**: Side-by-side comparison table and grouped bar chart comparing zero-shot COCO pretrained YOLO (~0% mAP) vs. fine-tuned YOLO to demonstrate transfer learning impact.
- **Confusion Matrix**: Normalized 10×10 confusion matrix (9 pattern classes + 1 background class) distinguishing class-to-class confusion from background false positives / missed detections.
- **Qualitative Visual Samples**: 6 curated visual figures (Ideal True Positive, Multi-pattern chart, Rare class success, Class confusion error, Background false positive, Missed pattern false negative).
- **Failure Mode Analysis**: Dedicated section documenting 4 failure modes: Timeframe density, Technical indicator clutter, Truncated formations at right boundary, and Log vs. Linear price scales.
