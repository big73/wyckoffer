"""
split_datasets.py — Dataset Splitting & Preprocessing Pipeline
==============================================================
Reads a merged dataset, performs multilabel stratified splitting (70/20/10),
applies letterboxing (640x640) with coordinate adjustment, and generates a
50-image verification grid artifact.
"""
from __future__ import annotations

import argparse
import logging
import random
import shutil
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml

try:
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
except ImportError:
    import sys
    sys.exit("Please install iterative-stratification (uv add iterative-stratification scikit-learn or uv sync)")

logger = logging.getLogger(__name__)

# Colors for bounding boxes on the grid artifact
CLASS_COLORS = [
    (255, 56, 56),   # Red
    (255, 157, 151), # Light Red
    (255, 112, 31),  # Orange
    (255, 178, 29),  # Yellow
    (207, 210, 49),  # Olive
    (72, 249, 10),   # Green
    (146, 204, 23),  # Yellow-Green
    (61, 219, 134),  # Mint
    (26, 147, 52),   # Dark Green
]

def letterbox_image_and_boxes(
    img_path: Path,
    label_path: Path,
    out_img_path: Path,
    out_label_path: Path,
    target_size: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114)
) -> Optional[np.ndarray]:
    """
    Reads an image, resizes it with letterboxing to target_size, 
    adjusts YOLO boxes, and saves them to the output paths.
    Returns the processed image array for artifact generation.
    """
    image = cv2.imread(str(img_path))
    if image is None:
        logger.warning(f"Failed to read image: {img_path}")
        return None

    shape = image.shape[:2]  # [height, width]
    r = min(target_size[0] / shape[0], target_size[1] / shape[1])
    
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw = target_size[1] - new_unpad[0]
    dh = target_size[0] - new_unpad[1]
    
    dw /= 2
    dh /= 2
    
    if shape[::-1] != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
        
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    
    padded_img = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    cv2.imwrite(str(out_img_path), padded_img)
    
    # Adjust labels
    if not label_path.exists():
        out_label_path.write_text("")
        return padded_img
        
    lines = label_path.read_text(encoding="utf-8").splitlines()
    adjusted_lines = []
    
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
            
        cls_id = int(parts[0])
        x, y, w, h = map(float, parts[1:])
        
        # Adjust coordinates
        new_x = (x * new_unpad[0] + left) / target_size[1]
        new_y = (y * new_unpad[1] + top) / target_size[0]
        new_w = (w * new_unpad[0]) / target_size[1]
        new_h = (h * new_unpad[1]) / target_size[0]
        
        adjusted_lines.append(f"{cls_id} {new_x:.6f} {new_y:.6f} {new_w:.6f} {new_h:.6f}")
        
    out_label_path.write_text("\n".join(adjusted_lines) + "\n", encoding="utf-8")
    return padded_img

def load_dataset_matrix(labels_dir: Path, num_classes: int = 9) -> tuple[list[Path], np.ndarray]:
    """
    Scans the labels directory and returns:
      - list of label file paths
      - a binary matrix (N x num_classes) where 1 indicates presence of a class
    """
    files = sorted(labels_dir.glob("*.txt"))
    matrix = []
    valid_files = []
    
    for f in files:
        classes = set()
        for line in f.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if parts:
                try:
                    classes.add(int(parts[0]))
                except ValueError:
                    pass
        
        row = [0] * num_classes
        for c in classes:
            if 0 <= c < num_classes:
                row[c] = 1
        
        matrix.append(row)
        valid_files.append(f)
        
    return valid_files, np.array(matrix)

def generate_grid_artifact(
    images_list: list[tuple[np.ndarray, list[str]]],
    output_path: Path,
    cols: int = 10,
    rows: int = 5,
    img_size: int = 128
):
    """
    Generates a visual grid of 50 images with bounding boxes drawn.
    """
    grid_h = rows * img_size
    grid_w = cols * img_size
    grid = np.full((grid_h, grid_w, 3), 255, dtype=np.uint8)
    
    for i, (img, lines) in enumerate(images_list[:cols*rows]):
        r = i // cols
        c = i % cols
        
        # Resize image for the grid cell
        thumb = cv2.resize(img, (img_size, img_size))
        
        # Draw boxes
        for line in lines:
            parts = line.strip().split()
            if len(parts) == 5:
                cls_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])
                
                # Convert back to absolute for thumbnail
                abs_x = int(x * img_size)
                abs_y = int(y * img_size)
                abs_w = int(w * img_size)
                abs_h = int(h * img_size)
                
                x1 = max(0, abs_x - abs_w // 2)
                y1 = max(0, abs_y - abs_h // 2)
                x2 = min(img_size, abs_x + abs_w // 2)
                y2 = min(img_size, abs_y + abs_h // 2)
                
                color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
                cv2.rectangle(thumb, (x1, y1), (x2, y2), color, 1)
        
        y_offset = r * img_size
        x_offset = c * img_size
        grid[y_offset:y_offset+img_size, x_offset:x_offset+img_size] = thumb
        
    cv2.imwrite(str(output_path), grid)

def main(args: argparse.Namespace):
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    
    if not input_dir.exists():
        sys.exit(f"Input directory {input_dir} does not exist.")
        
    # Read existing data.yaml
    data_yaml_path = input_dir / "data.yaml"
    if not data_yaml_path.exists():
        sys.exit(f"Missing {data_yaml_path}")
        
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
        
    num_classes = data_cfg.get("nc", 9)
    
    labels_dir = input_dir / "labels"
    images_dir = input_dir / "images"
    
    logger.info("Loading dataset matrix for stratified splitting...")
    files, y = load_dataset_matrix(labels_dir, num_classes)
    X = np.arange(len(files))
    
    logger.info(f"Total valid samples: {len(X)}")
    
    # 70% train, 30% temp
    msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=args.seed)
    train_idx, temp_idx = next(msss.split(X, y))
    
    # temp is 30% of total. We want 20% val, 10% test.
    # So test is 1/3 of temp, val is 2/3 of temp.
    msss_temp = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=1/3, random_state=args.seed)
    val_idx_rel, test_idx_rel = next(msss_temp.split(temp_idx, y[temp_idx]))
    
    val_idx = temp_idx[val_idx_rel]
    test_idx = temp_idx[test_idx_rel]
    
    splits = {
        "train": [files[i] for i in train_idx],
        "val": [files[i] for i in val_idx],
        "test": [files[i] for i in test_idx],
    }
    
    logger.info(f"Split sizes: Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}")
    
    artifact_images = []
    
    for split_name, split_files in splits.items():
        logger.info(f"Processing {split_name} split...")
        split_img_dir = output_dir / split_name / "images"
        split_label_dir = output_dir / split_name / "labels"
        
        split_img_dir.mkdir(parents=True, exist_ok=True)
        split_label_dir.mkdir(parents=True, exist_ok=True)
        
        for label_file in split_files:
            # Find corresponding image
            img_file = None
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                p = images_dir / (label_file.stem + ext)
                if p.exists():
                    img_file = p
                    break
            
            if not img_file:
                logger.warning(f"No image found for label {label_file.name}")
                continue
                
            out_img = split_img_dir / img_file.name
            out_label = split_label_dir / label_file.name
            
            padded_img = letterbox_image_and_boxes(img_file, label_file, out_img, out_label)
            
            # Collect for artifact if we need more and it's the train split
            if split_name == "train" and padded_img is not None and len(artifact_images) < 50:
                adjusted_lines = out_label.read_text(encoding="utf-8").splitlines()
                artifact_images.append((padded_img, adjusted_lines))
                
    # Generate artifact
    if artifact_images:
        logger.info("Generating 50-image verification grid artifact...")
        artifact_path = output_dir / "sample_grid.jpg"
        generate_grid_artifact(artifact_images, artifact_path)
        
    # Write new data.yaml
    data_cfg["train"] = str((output_dir / "train" / "images").absolute())
    data_cfg["val"] = str((output_dir / "val" / "images").absolute())
    data_cfg["test"] = str((output_dir / "test" / "images").absolute())
    
    out_yaml = output_dir / "data.yaml"
    with open(out_yaml, "w", encoding="utf-8") as f:
        yaml.dump(data_cfg, f, sort_keys=False)
        
    logger.info(f"Done! Merged dataset split and saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, required=True, help="Path to the merged dataset directory")
    parser.add_argument("--output", type=str, required=True, help="Path to the output split dataset directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratification")
    
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main(parser.parse_args())
