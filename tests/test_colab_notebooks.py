"""Tests for Colab notebook blueprint generation and recipe verification."""

import json
from pathlib import Path
import pytest
from generate_colab_notebook import (
    generate_benchmark_notebook,
    generate_finetuning_notebook,
    main,
)


def test_notebooks_generation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Test that main() generates both valid JSON notebooks."""
    monkeypatch.chdir(tmp_path)
    main()

    bench_file = tmp_path / "01_yolo_chartist_benchmark.ipynb"
    fine_file = tmp_path / "02_yolo_chartist_finetuning.ipynb"

    assert bench_file.exists(), "Benchmark notebook was not created"
    assert fine_file.exists(), "Fine-tuning notebook was not created"

    bench_data = json.loads(bench_file.read_text(encoding="utf-8"))
    fine_data = json.loads(fine_file.read_text(encoding="utf-8"))

    assert bench_data.get("nbformat") == 4
    assert fine_data.get("nbformat") == 4
    assert len(bench_data["cells"]) > 0
    assert len(fine_data["cells"]) > 0


def test_benchmark_notebook_spec_compliance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify that the benchmark notebook adheres to specs: zero-shot baseline, chart-safe augmentations, test split."""
    monkeypatch.chdir(tmp_path)
    generate_benchmark_notebook()

    bench_file = tmp_path / "01_yolo_chartist_benchmark.ipynb"
    content = bench_file.read_text(encoding="utf-8")

    # Chart-safe augmentations: flips and arbitrary rotations disabled
    assert "fliplr=0.0" in content, "fliplr=0.0 must be explicitly specified to prevent temporal reversal"
    assert "flipud=0.0" in content, "flipud=0.0 must be explicitly specified"
    assert "degrees=0.0" in content, "degrees=0.0 must be explicitly specified"
    assert "shear=0.0" in content, "shear=0.0 must be explicitly specified"

    # Zero-shot baseline evaluation
    assert "Zero-Shot" in content or "zero-shot" in content or "zero_shot" in content
    assert "split='test'" in content or 'split="test"' in content, "Benchmark / validation should evaluate on test split"


def test_finetuning_notebook_spec_compliance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify fine-tuning recipe compliance: AdamW, Cosine LR, patience, save_period=5, resumption."""
    monkeypatch.chdir(tmp_path)
    generate_finetuning_notebook()

    fine_file = tmp_path / "02_yolo_chartist_finetuning.ipynb"
    content = fine_file.read_text(encoding="utf-8")

    assert "optimizer='AdamW'" in content or 'optimizer="AdamW"' in content
    assert "cos_lr=True" in content
    assert "save_period=5" in content
    assert "patience=15" in content
    assert "fliplr=0.0" in content
    assert "resume=True" in content
