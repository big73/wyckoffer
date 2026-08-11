# Define chartist pattern taxonomy for annotation
<!-- wayfinder:grilling | status: open | assignee: agent -->
<!-- blocked-by: 01-dataset-survey -->

## Question

How should each of the 13 target patterns be precisely defined for the purpose of YOLO bounding-box annotation?

- What is the canonical visual definition of each pattern (key structural elements, required price action)?
- What does the bounding box enclose — the full pattern extent, or a tighter region around the key reversal zone?
- How are ambiguous cases handled (a pattern that simultaneously qualifies as two classes)?
- How are partial patterns handled (pattern still forming at the right edge of the chart window)?
- Does the taxonomy need a "negative" or "other" class for non-pattern regions?

This decision is grounded in what the dataset survey (01) reveals about how existing public datasets define and annotate these patterns — the taxonomy should align with or explicitly diverge from the dominant convention.

**Blocks**: Define dataset preprocessing pipeline (05), Define evaluation protocol (08)

## Resolution
<!-- status: closed -->

**Answer**: Canonical annotation conventions for the 8 in-scope patterns:

1. **Bounding box extent**: full pattern extent — the box spans from the leftmost bar of the pattern to the rightmost bar (breakout point). Wicks included if they are part of the structural high/low that defines the pattern.

2. **Ambiguous instances**: single dominant label per image region. Precedence hierarchy (most specific wins):
   > Head & Shoulders > Triple Top/Bottom > Double Top/Bottom > Ascending Triangle > Descending Triangle > Symmetrical Triangle

3. **Partial patterns**: excluded from the dataset. Only fully-formed patterns with the breakout visible are labelled.

4. **Negative class**: none. YOLO's implicit background handling is sufficient.

5. **Class names** (canonical, for YOLO `data.yaml`):
   - `double_bottom`, `double_top`
   - `head_and_shoulders_top`, `head_and_shoulders_bottom`
   - `triple_bottom`, `triple_top`
   - `ascending_triangle`, `descending_triangle`, `symmetrical_triangle`

   *(9 classes because Head & Shoulders has a bullish and bearish variant.)*
