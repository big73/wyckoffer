# Survey public datasets for chartist patterns
<!-- wayfinder:research | status: open | assignee: - -->

## Question

What labelled datasets for chartist pattern detection exist on Roboflow, Kaggle, and HuggingFace?

Specifically:
- Which of the 13 target patterns are represented? (Double Bottom, Double Top, Head & Shoulders, Triple Bottom, Triple Top, Ascending Triangle, Descending Triangle, Symmetrical Triangle, Bullish Flag, Bearish Flag, Bullish Pennant, Bearish Pennant, Wedges)
- How large is each dataset (image count, class distribution)?
- What annotation format is used (YOLO, COCO, Pascal VOC)?
- What instrument types and timeframes are represented (equity, crypto, forex; daily, 4h, 1h, etc.)?
- What license applies?
- Are datasets combinable without license conflict?

**Blocks**: Survey chartist pattern taxonomy (03), Define dataset preprocessing pipeline (05), Define benchmark protocol (04)

## Resolution
<!-- status: closed -->

**Answer**: No single public dataset covers all 13 patterns. The viable strategy is:
1. **Merge Roboflow datasets** (primarily `ebtihel/chart-pattern`, CC BY 4.0) for Double/Triple Tops/Bottoms, Head & Shoulders, and Triangles (~1,400–2,000+ images after merge).
2. **Synthetic generation required** for Flags (Bullish/Bearish), Pennants (Bullish/Bearish), and Wedges — these are absent or near-absent in all surveyed public datasets.
3. Class label mapping across datasets is a non-trivial preprocessing step (e.g. "Triangle" → "Ascending/Descending Triangle").
4. Licensing: CC BY 4.0 across all usable sources — combinable for research/course use.
5. Instrument/timeframe: instrument-agnostic confirmed by dataset reality (mixed crypto/equity/forex).

**Research artefact**: `.wayfinder/research/01-dataset-survey-findings.md`
