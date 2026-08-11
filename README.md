# YOLO Chartist Pattern Detection

End-to-end YOLO fine-tuning pipeline for detecting 9 canonical chartist
patterns in financial chart images. Built for Alyra course modules in
computer vision and financial machine learning.

---

## Quick start (local or Colab)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your Roboflow API key
export ROBOFLOW_API_KEY="your_api_key_here"
# — or pass it inline with --api-key

# 3. Run the dataset acquisition & remapping step
python merge_datasets.py \
    --config dataset_config.yaml \
    --output ./data/merged \
    --download-dir ./data/downloads

# 4. Inspect results
#    data/merged/data.yaml          — canonical class list
#    data/merged/labels/*.txt       — remapped YOLO annotations
#    data/merged/images/*           — corresponding chart images
```

Run `python merge_datasets.py --help` for the full option reference.

---

## Canonical class taxonomy (9 classes)

| Index | Class name |
|------:|------------|
| 0 | `head_and_shoulders` |
| 1 | `inverse_head_and_shoulders` |
| 2 | `double_top` |
| 3 | `double_bottom` |
| 4 | `triple_top` |
| 5 | `triple_bottom` |
| 6 | `ascending_triangle` |
| 7 | `descending_triangle` |
| 8 | `symmetrical_triangle` |

---

## Adding a new source dataset

All source-dataset configuration lives in **`dataset_config.yaml`** — no
code changes are required.

1. Find the dataset on [Roboflow Universe](https://universe.roboflow.com).
   Copy the `workspace` and `project` slugs from the URL:
   `https://universe.roboflow.com/<workspace>/<project>`

2. Append an entry under `sources:` in `dataset_config.yaml`:

   ```yaml
   - name: "my-new-source"
     roboflow:
       workspace: "my-workspace"
       project:   "my-project"
       version:   1
     label_map:
       # Map every class name in the source's data.yaml → a canonical class
       "double top pattern": "double_top"
       "head-and-shoulders": "head_and_shoulders"
       # … one entry per source class
   ```

3. The `label_map` keys must match the source dataset's class names
   **exactly** (case-sensitive). You can find them in the downloaded
   `data.yaml` under the `names:` key.

4. Re-run `merge_datasets.py`. The script is idempotent — re-running it
   on an existing output directory produces identical results.

---

## Running tests

```bash
python3 -m pytest tests/ -v
```

The test suite (Seam 1 — Preprocessing & Data Pipeline) covers class
remapping, coordinate validation, idempotency, and drop reporting. No
Roboflow API key or network access is required.

---

## Project structure

```
.
├── merge_datasets.py       # Ticket 01: dataset acquisition & class remapping
├── dataset_config.yaml     # Source-dataset registry (single config to edit)
├── requirements.txt        # Python dependencies
├── specs-project.md        # Full technical specification
└── tests/
    └── test_merge_datasets.py  # Seam 1 test suite (pytest)
```
