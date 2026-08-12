import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml

from split_datasets import load_dataset_matrix, letterbox_image_and_boxes

def test_load_dataset_matrix():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        labels_dir = tmp_path / "labels"
        labels_dir.mkdir()
        
        (labels_dir / "1.txt").write_text("0 0.5 0.5 0.1 0.1\n2 0.5 0.5 0.2 0.2")
        (labels_dir / "2.txt").write_text("1 0.5 0.5 0.1 0.1")
        (labels_dir / "3.txt").write_text("")
        
        files, y = load_dataset_matrix(labels_dir, num_classes=3)
        
        assert len(files) == 3
        assert y.shape == (3, 3)
        
        # 1.txt has class 0 and 2
        assert np.array_equal(y[0], [1, 0, 1])
        # 2.txt has class 1
        assert np.array_equal(y[1], [0, 1, 0])
        # 3.txt has no classes
        assert np.array_equal(y[2], [0, 0, 0])

def test_letterbox_image_and_boxes():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        
        # Create a dummy image 100x200 (width=200, height=100)
        img_path = tmp_path / "img.jpg"
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        img[25:75, 50:150] = (255, 255, 255) # White rectangle in the middle
        cv2.imwrite(str(img_path), img)
        
        # Dummy label: class 0, x=0.5, y=0.5, w=0.5, h=0.5
        # Absolute coords in original image: x=100, y=50, w=100, h=50
        label_path = tmp_path / "label.txt"
        label_path.write_text("0 0.500000 0.500000 0.500000 0.500000")
        
        out_img_path = tmp_path / "out_img.jpg"
        out_label_path = tmp_path / "out_label.txt"
        
        padded_img = letterbox_image_and_boxes(
            img_path, label_path, out_img_path, out_label_path, target_size=(640, 640)
        )
        
        assert padded_img is not None
        assert padded_img.shape == (640, 640, 3)
        
        # r = 640 / 200 = 3.2
        # new_w = 640, new_h = 320
        # dw = 0, dh = 320
        # padding top = 160, bottom = 160
        
        # original absolute center: x=100, y=50
        # new unpadded absolute center: x=320, y=160
        # new padded absolute center: x=320, y=160+160=320
        # normalized new center: x=320/640=0.5, y=320/640=0.5
        
        # original absolute w=100, h=50
        # new unpadded absolute w=320, h=160
        # normalized new w=320/640=0.5, h=160/640=0.25
        
        adjusted_label = out_label_path.read_text().strip()
        parts = adjusted_label.split()
        
        assert int(parts[0]) == 0
        assert abs(float(parts[1]) - 0.5) < 1e-4
        assert abs(float(parts[2]) - 0.5) < 1e-4
        assert abs(float(parts[3]) - 0.5) < 1e-4
        assert abs(float(parts[4]) - 0.25) < 1e-4
