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
| :------: | :-----------: |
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

## Pipeline & Architecture

1. **Dataset Acquisition & Remapping**: [`merge_datasets.py`](file:///home/yassine/Projects/alyra/AI/YOLO/yolo-pretrained/merge_datasets.py)
   - Downloads Roboflow Universe public datasets and remaps labels to the 9 canonical classes.
2. **Multilabel Stratification & Letterboxing**: [`split_datasets.py`](file:///home/yassine/Projects/alyra/AI/YOLO/yolo-pretrained/split_datasets.py)
   - 70/20/10 train/val/test stratified splitting, 640×640 letterboxing, coordinate validation, and sample grid generation.
3. **Colab Notebook Blueprints**: [`generate_colab_notebook.py`](file:///home/yassine/Projects/alyra/AI/YOLO/yolo-pretrained/generate_colab_notebook.py)
   - `01_yolo_chartist_benchmark.ipynb`: 11-model multi-axis benchmark (v8–v12 Nano/Small + YOLO11m anchor).
   - `02_yolo_chartist_finetuning.ipynb`: AdamW fine-tuning recipe with Google Drive checkpointing & auto-resume.
   - `03_yolo_chartist_evaluation.ipynb`: Zero-shot COCO baseline vs fine-tuned model evaluation.
4. **Evaluation & Baseline Report**: [`evaluation_report.md`](file:///home/yassine/Projects/alyra/AI/YOLO/yolo-pretrained/evaluation_report.md)
   - 4-axis comparison table, per-class breakdown, 10×10 confusion matrix, qualitative figures, and financial failure modes.
5. **Inference Backend (Colab / Local)**: [`fastapi_backend.py`](file:///home/yassine/Projects/alyra/AI/YOLO/yolo-pretrained/fastapi_backend.py)
   - FastAPI `POST /predict` and `GET /health` with optional `cloudflared` tunnel for public HTTPS endpoint.
6. **Interactive Demo Application**: [`app.py`](file:///home/yassine/Projects/alyra/AI/YOLO/yolo-pretrained/app.py)
   - Streamlit application with side-by-side 2-column view, real-time confidence/IoU sliders, and fallback **Offline Demo Mode**.

---

## Running the Streamlit App

### Option A: Via l'environnement virtuel activé (recommandé)

```bash
# 1. Activer l'environnement virtuel
source .venv/bin/activate

# 2. Lancer l'application Streamlit
streamlit run app.py
```

### Option B: Commande directe avec le chemin `.venv`

```bash
# Lancer directement avec l'exécutable du venv
.venv/bin/streamlit run app.py
```

### Option C: Lancer avec le backend FastAPI local

```bash
# Terminal 1 - Démarrer l'API :
.venv/bin/python fastapi_backend.py --weights yolo11s.pt --port 8000

# Terminal 2 - Lancer Streamlit :
.venv/bin/streamlit run app.py
```

---

## Running tests

```bash
python -m pytest tests/ -v
```

All 53 unit and integration tests validate the data pipeline, notebook generators, FastAPI backend endpoints, and Streamlit application helpers.

---

## Project structure

```text
.
├── 01_yolo_chartist_benchmark.ipynb   # Colab benchmark blueprint (11 models)
├── 02_yolo_chartist_finetuning.ipynb  # Colab fine-tuning recipe with checkpoints
├── 03_yolo_chartist_evaluation.ipynb  # Colab evaluation & metrics blueprint
├── app.py                             # Streamlit interactive demo app
├── dataset_config.yaml                # Source-dataset registry (Roboflow)
├── evaluation_report.md               # Baseline & evaluation analysis report
├── fastapi_backend.py                 # FastAPI inference server & Cloudflare tunnel
├── generate_colab_notebook.py         # Notebook generator script
├── generate_samples.py                # Pre-computed sample generator for offline demo
├── merge_datasets.py                  # Dataset acquisition & class remapping
├── requirements.txt                   # Project dependencies
├── samples/                           # Pre-computed samples for Offline Demo Mode
├── specs-project.md                   # Full technical specification
├── split_datasets.py                  # 70/20/10 stratification & letterboxing
└── tests/                             # Pytest test suite (53 tests)
    ├── test_colab_notebooks.py
    ├── test_fastapi_backend.py
    ├── test_merge_datasets.py
    ├── test_split_datasets.py
    └── test_streamlit_app.py
```
