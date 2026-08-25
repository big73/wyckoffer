"""Tests for Colab notebook blueprint generation and recipe verification."""

import json
from pathlib import Path
import pytest
from scripts.generate_colab_notebook import (
    generate_benchmark_notebook,
    generate_finetuning_notebook,
    generate_evaluation_notebook,
    generate_bridge_notebook,
    main,
)


def test_notebooks_generation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Test that main() generates all four valid JSON notebooks."""
    monkeypatch.chdir(tmp_path)
    main()

    bench_file = tmp_path / "01_yolo_chartist_benchmark.ipynb"
    fine_file = tmp_path / "02_yolo_chartist_finetuning.ipynb"
    eval_file = tmp_path / "03_yolo_chartist_evaluation.ipynb"
    bridge_file = tmp_path / "04_colab_bridge_quickstart.ipynb"

    assert bench_file.exists(), "Benchmark notebook was not created"
    assert fine_file.exists(), "Fine-tuning notebook was not created"
    assert eval_file.exists(), "Evaluation notebook was not created"
    assert bridge_file.exists(), "Bridge quickstart notebook was not created"

    for file_path in [bench_file, fine_file, eval_file, bridge_file]:
        raw_text = file_path.read_text(encoding="utf-8")
        assert "fastapi_backend" not in raw_text, f"{file_path.name} contains deprecated fastapi_backend reference"
        nb_data = json.loads(raw_text)
        assert nb_data.get("nbformat") == 4
        assert len(nb_data["cells"]) > 0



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


def test_evaluation_notebook_spec_compliance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify evaluation notebook compliance: 10x10 confusion matrix, zero-shot vs fine-tuned comparison, failure modes."""
    monkeypatch.chdir(tmp_path)
    generate_evaluation_notebook()

    eval_file = tmp_path / "03_yolo_chartist_evaluation.ipynb"
    content = eval_file.read_text(encoding="utf-8")

    assert "confusion_matrix" in content or "Confusion Matrix" in content
    assert "split='test'" in content or 'split="test"' in content
    assert "Zero-Shot" in content or "zero_shot" in content
    assert "qualitative" in content.lower() or "figure" in content.lower()
    assert "failure mode" in content.lower() or "timeframe" in content.lower()
