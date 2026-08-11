"""
Tests for merge_datasets.py — Seam 1: Preprocessing & Data Pipeline.

Seam boundaries:
  - build_label_map       : source label string  → canonical class index
  - build_id_remap        : source class index   → canonical class index
  - validate_and_remap_annotation : one YOLO .txt line → remapped line or None
  - load_source_config    : YAML file            → config dict
  - process_dataset       : source dir + remap   → merged output dir + drop report

All tests use tmp_path fixtures; no filesystem side-effects, no Roboflow API.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from merge_datasets import (
    build_id_remap,
    build_label_map,
    load_source_config,
    process_dataset,
    validate_and_remap_annotation,
)

# ---------------------------------------------------------------------------
# Shared fixtures / constants
# ---------------------------------------------------------------------------

CANONICAL_CLASSES = [
    "head_and_shoulders",           # 0
    "inverse_head_and_shoulders",   # 1
    "double_top",                   # 2
    "double_bottom",                # 3
    "triple_top",                   # 4
    "triple_bottom",                # 5
    "ascending_triangle",           # 6
    "descending_triangle",          # 7
    "symmetrical_triangle",         # 8
]


# ---------------------------------------------------------------------------
# build_label_map
# ---------------------------------------------------------------------------

class TestBuildLabelMap:
    def test_known_label_maps_to_correct_index(self):
        cfg = {"head and shoulders top": "head_and_shoulders"}
        result = build_label_map(cfg, CANONICAL_CLASSES)
        assert result["head and shoulders top"] == 0

    def test_multiple_source_labels_map_correctly(self):
        cfg = {"double top": "double_top", "double bottom": "double_bottom"}
        result = build_label_map(cfg, CANONICAL_CLASSES)
        assert result["double top"] == 2
        assert result["double bottom"] == 3

    def test_all_nine_canonical_classes_are_reachable(self):
        cfg = {cls: cls for cls in CANONICAL_CLASSES}
        result = build_label_map(cfg, CANONICAL_CLASSES)
        for i, cls in enumerate(CANONICAL_CLASSES):
            assert result[cls] == i

    def test_unknown_canonical_label_raises_key_error(self):
        cfg = {"some pattern": "nonexistent_class"}
        with pytest.raises(KeyError, match="nonexistent_class"):
            build_label_map(cfg, CANONICAL_CLASSES)

    def test_empty_source_map_returns_empty_dict(self):
        assert build_label_map({}, CANONICAL_CLASSES) == {}


# ---------------------------------------------------------------------------
# build_id_remap
# ---------------------------------------------------------------------------

class TestBuildIdRemap:
    def test_source_index_maps_to_canonical_index(self):
        source_classes = ["head and shoulders top", "double top"]
        label_map = {"head and shoulders top": 0, "double top": 2}
        result = build_id_remap(source_classes, label_map)
        assert result[0] == 0
        assert result[1] == 2

    def test_single_class_source(self):
        source_classes = ["ascending triangle"]
        label_map = {"ascending triangle": 6}
        result = build_id_remap(source_classes, label_map)
        assert result[0] == 6

    def test_unmapped_source_class_raises_key_error(self):
        source_classes = ["unknown pattern"]
        label_map = {}  # nothing mapped
        with pytest.raises(KeyError, match="unknown pattern"):
            build_id_remap(source_classes, label_map)


# ---------------------------------------------------------------------------
# validate_and_remap_annotation
# ---------------------------------------------------------------------------

class TestValidateAndRemapAnnotation:
    # id_remap: source 0 → canonical 2,  source 1 → canonical 3
    ID_REMAP: dict[int, int] = {0: 2, 1: 3}

    def test_valid_line_is_remapped(self):
        line = "0 0.5 0.5 0.3 0.4"
        result = validate_and_remap_annotation(line, self.ID_REMAP)
        assert result is not None
        parts = result.split()
        assert parts[0] == "2"                       # class remapped
        assert float(parts[1]) == pytest.approx(0.5)
        assert float(parts[2]) == pytest.approx(0.5)
        assert float(parts[3]) == pytest.approx(0.3)
        assert float(parts[4]) == pytest.approx(0.4)

    def test_second_class_remapped_correctly(self):
        line = "1 0.2 0.3 0.4 0.5"
        result = validate_and_remap_annotation(line, self.ID_REMAP)
        assert result is not None
        assert result.split()[0] == "3"

    # ── Coordinate bound failures ─────────────────────────────────────────

    def test_x_greater_than_one_returns_none(self):
        assert validate_and_remap_annotation("0 1.1 0.5 0.3 0.4", self.ID_REMAP) is None

    def test_x_negative_returns_none(self):
        assert validate_and_remap_annotation("0 -0.1 0.5 0.3 0.4", self.ID_REMAP) is None

    def test_y_greater_than_one_returns_none(self):
        assert validate_and_remap_annotation("0 0.5 1.5 0.3 0.4", self.ID_REMAP) is None

    def test_w_greater_than_one_returns_none(self):
        assert validate_and_remap_annotation("0 0.5 0.5 1.1 0.4", self.ID_REMAP) is None

    def test_h_greater_than_one_returns_none(self):
        assert validate_and_remap_annotation("0 0.5 0.5 0.3 2.0", self.ID_REMAP) is None

    # ── Zero-area failures ────────────────────────────────────────────────

    def test_zero_width_returns_none(self):
        assert validate_and_remap_annotation("0 0.5 0.5 0.0 0.4", self.ID_REMAP) is None

    def test_zero_height_returns_none(self):
        assert validate_and_remap_annotation("0 0.5 0.5 0.3 0.0", self.ID_REMAP) is None

    def test_negative_width_returns_none(self):
        assert validate_and_remap_annotation("0 0.5 0.5 -0.1 0.4", self.ID_REMAP) is None

    def test_negative_height_returns_none(self):
        assert validate_and_remap_annotation("0 0.5 0.5 0.3 -0.1", self.ID_REMAP) is None

    # ── Class remapping failures ──────────────────────────────────────────

    def test_unmapped_class_id_returns_none(self):
        assert validate_and_remap_annotation("99 0.5 0.5 0.3 0.4", self.ID_REMAP) is None

    # ── Malformed lines ───────────────────────────────────────────────────

    def test_too_few_fields_returns_none(self):
        assert validate_and_remap_annotation("0 0.5 0.5", self.ID_REMAP) is None

    def test_too_many_fields_returns_none(self):
        assert validate_and_remap_annotation("0 0.5 0.5 0.3 0.4 0.9", self.ID_REMAP) is None

    def test_empty_line_returns_none(self):
        assert validate_and_remap_annotation("", self.ID_REMAP) is None

    def test_whitespace_only_returns_none(self):
        assert validate_and_remap_annotation("   ", self.ID_REMAP) is None

    def test_non_numeric_fields_return_none(self):
        assert validate_and_remap_annotation("a 0.5 0.5 0.3 0.4", self.ID_REMAP) is None

    # ── Boundary values ───────────────────────────────────────────────────

    def test_boundary_zero_coordinates_are_valid(self):
        # x=0, y=0, w=1, h=1 are all on the [0,1] boundary
        result = validate_and_remap_annotation("0 0.0 0.0 1.0 1.0", self.ID_REMAP)
        assert result is not None

    def test_output_contains_six_decimal_places(self):
        result = validate_and_remap_annotation("0 0.5 0.5 0.3 0.4", self.ID_REMAP)
        assert result is not None
        parts = result.split()
        # Each coordinate should be formatted to 6 decimal places
        assert "." in parts[1]
        assert len(parts[1].split(".")[1]) == 6


# ---------------------------------------------------------------------------
# load_source_config
# ---------------------------------------------------------------------------

class TestLoadSourceConfig:
    def _write_config(self, tmp_path: Path, config: dict) -> Path:
        p = tmp_path / "dataset_config.yaml"
        p.write_text(yaml.dump(config), encoding="utf-8")
        return p

    def test_canonical_classes_are_parsed(self, tmp_path):
        cfg = {"canonical_classes": CANONICAL_CLASSES, "sources": []}
        path = self._write_config(tmp_path, cfg)
        result = load_source_config(path)
        assert result["canonical_classes"] == CANONICAL_CLASSES

    def test_canonical_class_count(self, tmp_path):
        cfg = {"canonical_classes": CANONICAL_CLASSES, "sources": []}
        path = self._write_config(tmp_path, cfg)
        result = load_source_config(path)
        assert len(result["canonical_classes"]) == 9

    def test_sources_list_is_parsed(self, tmp_path):
        cfg = {
            "canonical_classes": CANONICAL_CLASSES,
            "sources": [
                {
                    "name": "source-1",
                    "roboflow": {"workspace": "ws", "project": "proj", "version": 1},
                    "label_map": {"double top": "double_top"},
                }
            ],
        }
        path = self._write_config(tmp_path, cfg)
        result = load_source_config(path)
        assert len(result["sources"]) == 1
        assert result["sources"][0]["name"] == "source-1"

    def test_label_map_in_source_is_a_dict(self, tmp_path):
        cfg = {
            "canonical_classes": CANONICAL_CLASSES,
            "sources": [
                {
                    "name": "s",
                    "roboflow": {"workspace": "w", "project": "p", "version": 1},
                    "label_map": {"double top": "double_top"},
                }
            ],
        }
        path = self._write_config(tmp_path, cfg)
        result = load_source_config(path)
        assert isinstance(result["sources"][0]["label_map"], dict)

    def test_empty_sources_list_is_valid(self, tmp_path):
        cfg = {"canonical_classes": CANONICAL_CLASSES, "sources": []}
        path = self._write_config(tmp_path, cfg)
        result = load_source_config(path)
        assert result["sources"] == []


# ---------------------------------------------------------------------------
# process_dataset
# ---------------------------------------------------------------------------

class TestProcessDataset:
    # id_remap: source 0 → canonical 2,  source 1 → canonical 3
    ID_REMAP: dict[int, int] = {0: 2, 1: 3}

    def _make_source(self, root: Path, split: str = "train") -> Path:
        """Create a minimal Roboflow-style source dataset directory."""
        labels_dir = root / split / "labels"
        images_dir = root / split / "images"
        labels_dir.mkdir(parents=True)
        images_dir.mkdir(parents=True)
        # 2 valid annotations + 1 corrupt (x out-of-bounds)
        (labels_dir / "chart001.txt").write_text(
            "0 0.5 0.5 0.3 0.4\n"   # valid   → canonical class 2
            "0 1.5 0.5 0.3 0.4\n"   # corrupt → x=1.5 out of bounds
            "1 0.2 0.3 0.4 0.5\n",  # valid   → canonical class 3
            encoding="utf-8",
        )
        (images_dir / "chart001.jpg").write_bytes(b"fake-jpeg-bytes")
        return root

    def test_valid_annotations_written_with_remapped_classes(self, tmp_path):
        source_root = self._make_source(tmp_path / "source")
        output_dir = tmp_path / "merged"
        process_dataset("test-src", source_root, self.ID_REMAP, output_dir)

        out_labels = list((output_dir / "labels").glob("*.txt"))
        assert len(out_labels) == 1
        lines = [l for l in out_labels[0].read_text().splitlines() if l]
        assert len(lines) == 2
        assert lines[0].startswith("2 ")   # source 0 → canonical 2
        assert lines[1].startswith("3 ")   # source 1 → canonical 3

    def test_corrupt_annotation_counted_in_drop_report(self, tmp_path):
        source_root = self._make_source(tmp_path / "source")
        output_dir = tmp_path / "merged"
        report = process_dataset("test-src", source_root, self.ID_REMAP, output_dir)
        assert report["total"] == 3
        assert report["dropped"] == 1
        assert report["kept"] == 2

    def test_report_source_name_matches_argument(self, tmp_path):
        source_root = self._make_source(tmp_path / "source")
        output_dir = tmp_path / "merged"
        report = process_dataset("my-source", source_root, self.ID_REMAP, output_dir)
        assert report["source"] == "my-source"

    def test_images_are_copied_to_output(self, tmp_path):
        source_root = self._make_source(tmp_path / "source")
        output_dir = tmp_path / "merged"
        process_dataset("test-src", source_root, self.ID_REMAP, output_dir)
        images = list((output_dir / "images").glob("*"))
        assert len(images) == 1
        assert images[0].read_bytes() == b"fake-jpeg-bytes"

    def test_output_label_filename_prefixed_with_source_name(self, tmp_path):
        source_root = self._make_source(tmp_path / "source")
        output_dir = tmp_path / "merged"
        process_dataset("test-src", source_root, self.ID_REMAP, output_dir)
        out_labels = list((output_dir / "labels").glob("*.txt"))
        assert out_labels[0].name == "test-src_chart001.txt"

    def test_idempotent_second_run_produces_identical_output(self, tmp_path):
        source_root = self._make_source(tmp_path / "source")
        output_dir = tmp_path / "merged"
        process_dataset("test-src", source_root, self.ID_REMAP, output_dir)
        snapshot_1 = {
            f.name: f.read_text() for f in (output_dir / "labels").glob("*.txt")
        }
        process_dataset("test-src", source_root, self.ID_REMAP, output_dir)
        snapshot_2 = {
            f.name: f.read_text() for f in (output_dir / "labels").glob("*.txt")
        }
        assert snapshot_1 == snapshot_2

    def test_multiple_splits_are_all_processed(self, tmp_path):
        source_root = tmp_path / "source"
        for split in ("train", "valid", "test"):
            (source_root / split / "labels").mkdir(parents=True)
            (source_root / split / "images").mkdir(parents=True)
            (source_root / split / "labels" / f"{split}_chart.txt").write_text(
                "0 0.5 0.5 0.3 0.4\n", encoding="utf-8"
            )
            (source_root / split / "images" / f"{split}_chart.jpg").write_bytes(b"img")

        output_dir = tmp_path / "merged"
        report = process_dataset("multi-src", source_root, self.ID_REMAP, output_dir)
        # One annotation per split = 3 total, all valid
        assert report["total"] == 3
        assert report["kept"] == 3
        out_labels = list((output_dir / "labels").glob("*.txt"))
        assert len(out_labels) == 3

    def test_all_corrupt_file_produces_zero_kept(self, tmp_path):
        source_root = tmp_path / "source"
        (source_root / "train" / "labels").mkdir(parents=True)
        (source_root / "train" / "images").mkdir(parents=True)
        (source_root / "train" / "labels" / "bad.txt").write_text(
            "0 1.5 0.5 0.3 0.4\n"   # x > 1
            "0 0.5 0.5 0.0 0.4\n",  # w = 0
            encoding="utf-8",
        )
        output_dir = tmp_path / "merged"
        report = process_dataset("bad-src", source_root, self.ID_REMAP, output_dir)
        assert report["kept"] == 0
        assert report["dropped"] == 2
