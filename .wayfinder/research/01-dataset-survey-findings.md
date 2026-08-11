# Dataset Survey Findings: Chartist Pattern Detection

## Overview
This report surveys public datasets across Roboflow, Kaggle, and HuggingFace to identify the availability of the 13 target chartist patterns for YOLO object detection. 

### Target Patterns
1. Double Bottom | 2. Double Top | 3. Head and Shoulders | 4. Triple Bottom | 5. Triple Top
6. Ascending Triangle | 7. Descending Triangle | 8. Symmetrical Triangle 
9. Bullish Flag | 10. Bearish Flag | 11. Bullish Pennant | 12. Bearish Pennant | 13. Wedges

## 1. Roboflow Datasets
Roboflow Universe contains the most readily usable datasets for YOLO fine-tuning, though class coverage varies.

### A. Chart-pattern by ebtihel
- **Platform:** Roboflow Universe (`universe.roboflow.com/ebtihel/chart-pattern`)
- **Image Count:** ~1,400 images
- **Class Distribution:** Double Bottom, Double Top, Head and Shoulders, Triple Bottom, Triple Top, Ascending/Descending Triangles. Flags and Pennants are generally absent.
- **Annotation Format:** Multiple YOLO formats (v5, v8, v11), COCO, Pascal VOC.
- **Instruments / Timeframes:** General stock/crypto charts; timeframes not explicitly standardized.
- **License:** CC BY 4.0
- **Usability:** Directly usable for YOLO fine-tuning via direct export.
- **Quality Issues:** Community-labeled; potential inconsistencies in bounding box tightness (e.g., whether they include wicks or just bodies).

### B. Trading Pattern Analysis & Stock Pattern Recognition
- **Platform:** Roboflow Universe (multiple authors like TrafficLightML, matt)
- **Image Count:** Variable (few hundreds to a thousand).
- **Class Distribution:** Classic patterns (Head and Shoulders, Double Top/Bottom). Missing flags, pennants, wedges.
- **Annotation Format:** YOLO compatible (bounding boxes and sometimes keypoints).
- **Instruments / Timeframes:** Mix of crypto, forex, and equities.
- **License:** CC BY 4.0.
- **Usability:** Directly usable.

## 2. Kaggle Datasets
Kaggle datasets lean heavily towards raw OHLCV data or basic image classification captures lacking YOLO-compatible bounding box annotations.

### A. Stock Chart Patterns
- **Platform:** Kaggle
- **Image Count:** Varies; captured via TradingView screenshots.
- **Class Distribution:** Double tops, double bottoms.
- **Annotation Format:** Image classification (folder-based) rather than object detection (bounding boxes). 
- **Usability:** Requires manual annotation or conversion to YOLO format.

### B. Crypto Price Chart Patterns
- **Platform:** Kaggle
- **Class Distribution:** Includes ascending triangles and other basic crypto patterns.
- **Usability:** Primarily raw images or CSVs; not directly YOLO-ready.
- **Quality Issues:** High noise, requires significant preprocessing and manual labeling.

## 3. HuggingFace Resources
HuggingFace mostly hosts pre-trained weights rather than raw, YOLO-annotated chart datasets.

### A. foduucom/stockmarket-pattern-detection-yolov8
- **Platform:** HuggingFace Models
- **Class Distribution:** 'Head and shoulders bottom/top', 'M_Head', 'W_Bottom', 'Triangle'. Missing flags, pennants, wedges.
- **Annotation Format:** Pre-trained YOLOv8 model weights. 
- **Usability:** Excellent for transfer learning, but the underlying dataset is not openly available in a raw format on the hub.

## Synthesis and Assessment

### Combinability & License Conflicts
Most datasets on Roboflow and Kaggle use permissive licenses (CC BY 4.0 or CC0). They can be combined without legal conflicts for research and non-commercial fine-tuning. However, **class mapping** is a major hurdle (e.g., mapping one dataset's "Triangle" to another's "Ascending Triangle").

### Underrepresented and Absent Patterns
- **Severely Underrepresented:** Triple Top, Triple Bottom, Wedges.
- **Almost Entirely Absent:** Bullish Flag, Bearish Flag, Bullish Pennant, Bearish Pennant. 
*Note: Flags and pennants are rarely labeled in public CV datasets. Users typically generate them synthetically from raw OHLCV datasets.*

### Conclusion
There is no single dataset that covers all 13 patterns out-of-the-box for YOLO. To achieve full coverage, the project must:
1. Combine Roboflow datasets for Double/Triple Tops/Bottoms, Head & Shoulders, and Triangles.
2. Synthetically generate or manually annotate datasets for Flags, Pennants, and Wedges using raw OHLCV data from Kaggle.
