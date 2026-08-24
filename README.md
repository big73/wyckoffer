# YOLO Chartist Pattern Detection

End-to-end YOLO fine-tuning pipeline for detecting 9 canonical chartist
patterns in financial chart images. Built for Alyra course modules in
computer vision and financial machine learning.

---

## Quick start (local or Colab)

```bash
# 1. Install dependencies with UV
uv sync

# 2. Set your Roboflow API key
export ROBOFLOW_API_KEY="your_api_key_here"
# — or pass it inline with --api-key

# 3. Run the dataset acquisition & remapping step
uv run python -m data.merge \
    --config data/config.yaml \
    --output ./data/merged \
    --download-dir ./data/downloads

# 4. Inspect results
#    data/merged/data.yaml          — canonical class list
#    data/merged/labels/*.txt       — remapped YOLO annotations
#    data/merged/images/*           — corresponding chart images
```

Run `uv run python -m data.merge --help` for the full option reference.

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

All source-dataset configuration lives in **`data/config.yaml`** — no
code changes are required.

1. Find the dataset on [Roboflow Universe](https://universe.roboflow.com).
   Copy the `workspace` and `project` slugs from the URL:
   `https://universe.roboflow.com/<workspace>/<project>`

2. Append an entry under `sources:` in `data/config.yaml`:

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

4. Re-run `data.merge`. The script is idempotent — re-running it
   on an existing output directory produces identical results.

---

## Pipeline & Architecture

1. **Dataset Acquisition & Remapping**: `data/merge.py`
   - Downloads Roboflow Universe public datasets and remaps labels to the 9 canonical classes.
2. **Multilabel Stratification & Letterboxing**: `data/split.py`
   - 70/20/10 train/val/test stratified splitting, 640×640 letterboxing, coordinate validation, and sample grid generation.
3. **Colab Notebook Blueprints**: `scripts/generate_colab_notebook.py`
   - `notebooks/01_yolo_chartist_benchmark.ipynb`: 11-model multi-axis benchmark (v8–v12 Nano/Small + YOLO11m anchor).
   - `notebooks/02_yolo_chartist_finetuning.ipynb`: AdamW fine-tuning recipe with Google Drive checkpointing & auto-resume.
   - `notebooks/03_yolo_chartist_evaluation.ipynb`: Zero-shot COCO baseline vs fine-tuned model evaluation.
   - `notebooks/04_colab_bridge_quickstart.ipynb`: FastAPI + Cloudflare Tunnel bridge for Streamlit (< 2 min setup).
4. **Evaluation & Baseline Report**: `evaluation_report.md`
   - 4-axis comparison table, per-class breakdown, 10×10 confusion matrix, qualitative figures, and financial failure modes.
5. **Inference Backend (Colab / Local)**: `api/`
   - FastAPI `POST /predict` and `GET /health` with optional `cloudflared` tunnel for public HTTPS endpoint.
6. **Interactive Demo Application**: `front/app.py`
   - Streamlit application with side-by-side 2-column view, real-time confidence/IoU sliders, and fallback **Offline Demo Mode**.

---

## 🚀 Déploiement Streamlit Community Cloud

L'application est conçue pour être déployée sur [Streamlit Community Cloud](https://share.streamlit.io) avec un bridge GPU via Google Colab.

### Étape 1 : Déployer l'app Streamlit

1. ✅ Push le repo sur GitHub (`big73/wyckoffer`) — **déjà fait !**
2. Se connecter à [share.streamlit.io](https://share.streamlit.io) avec ton compte GitHub
3. "New app" → Repo: `big73/wyckoffer` → Branch: `main` → Main file: `front/app.py`
4. Cliquer "Deploy!" — Streamlit installe automatiquement les dépendances depuis `pyproject.toml`

### Étape 2 : Activer le Bridge Colab (GPU inference)

1. Ouvrir [`04_colab_bridge_quickstart.ipynb`](https://colab.research.google.com/github/big73/wyckoffer/blob/main/notebooks/04_colab_bridge_quickstart.ipynb) sur Google Colab
2. Exécuter toutes les cellules (Runtime → Run all)
3. Copier l'URL `https://xxx.trycloudflare.com` affichée
4. Coller cette URL dans le champ "Colab Backend API URL" de la sidebar Streamlit

### Préparer le dataset directement sur Colab

Les notebooks incluent la préparation complète du dataset sur Colab :
- Téléchargement depuis Roboflow Universe via l'API
- Fusion et remapping vers les 9 classes canoniques (`data/merge.py`)
- Stratification 70/20/10 avec letterboxing 640×640 (`data/split.py`)
- Sauvegarde automatique sur Google Drive

> **Prérequis :** une clé API Roboflow gratuite (configurable via Colab Secrets).

---

## Running the API

### Option A : Lancer directement avec uv (recommandé)

```bash
uv run uvicorn api.main:app --reload
```

### Option B : Lancer avec le frontend Streamlit

```bash
# Terminal 1 - Démarrer l'API :
uv run uvicorn api.main:app --reload --port 8000

# Terminal 2 - Lancer Streamlit :
uv run streamlit run front/app.py
```

### Option C : Docker Compose

```bash
docker compose up --build
```

- API accessible sur `http://localhost:8000`
- Front accessible sur `http://localhost:8501`

---

## Running tests

```bash
uv run pytest tests/ -v
```

All 53 unit and integration tests validate the data pipeline, notebook generators, FastAPI backend endpoints, and Streamlit application helpers.

---

## API Endpoints

### `GET /health`
```bash
curl http://127.0.0.1:8000/health
```

### `POST /predict`
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F "file=@/path/to/chart.jpg" \
  -F "conf_threshold=0.25" \
  -F "iou_threshold=0.45"
```

### `GET /docs`
Swagger UI — `http://127.0.0.1:8000/docs`

---

## Project structure

```text
.
├── api/                                   # FastAPI inference backend (package)
│   ├── __init__.py
│   ├── main.py                            # Lifespan, routes, CORS, entrypoint
│   ├── schemas.py                         # Pydantic models & canonical classes
│   ├── models/
│   │   ├── __init__.py
│   │   └── yolo_model.py                  # YOLO loading & chart inference
│   └── preprocess/
│       ├── __init__.py
│       └── image.py                       # Image reading & base64 encoding
├── front/                                 # Streamlit frontend
│   ├── __init__.py
│   └── app.py                             # Interactive demo app
├── colab/                                 # Google Colab helpers
│   ├── __init__.py
│   ├── server.py                          # Background uvicorn server
│   └── tunnel.py                          # Cloudflare Tunnel helper
├── data/                                  # Data pipeline scripts
│   ├── __init__.py
│   ├── merge.py                           # Dataset acquisition & class remapping
│   ├── split.py                           # 70/20/10 stratification & letterboxing
│   └── config.yaml                        # Source-dataset registry (Roboflow)
├── models/                                # Model weights (.gitkeep)
│   └── .gitkeep
├── notebooks/                             # Colab notebook blueprints
│   ├── 01_yolo_chartist_benchmark.ipynb
│   ├── 02_yolo_chartist_finetuning.ipynb
│   ├── 03_yolo_chartist_evaluation.ipynb
│   └── 04_colab_bridge_quickstart.ipynb
├── scripts/                               # Utility scripts
│   ├── __init__.py
│   ├── generate_colab_notebook.py         # Notebook generator
│   └── generate_samples.py               # Offline demo sample generator
├── samples/                               # Pre-computed samples for Offline Demo
├── tests/                                 # Pytest test suite (53 tests)
│   ├── __init__.py
│   ├── test_api.py
│   ├── test_colab_notebooks.py
│   ├── test_merge.py
│   ├── test_split.py
│   └── test_streamlit_app.py
├── .streamlit/
│   └── config.toml                        # Streamlit theme & server config
├── Dockerfile                             # Docker image (API server)
├── docker-compose.yml                     # API + Frontend multi-service
├── pyproject.toml                         # UV project config & dependencies
├── uv.lock                               # Deterministic dependency lock
├── evaluation_report.md                   # Baseline & evaluation analysis
├── specs-project.md                       # Full technical specification
└── README.md
```
