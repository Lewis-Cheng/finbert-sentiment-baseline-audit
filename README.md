# FinBERT Sentiment Baseline & Engineering Audit

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-BERT-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/API-Flask%20REST-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

This repository preserves the baseline **ProsusAI FinBERT** financial sentiment classification codebase (training workflow, batch predictor, and Flask REST API) alongside a comprehensive **ML & Software Engineering Architecture Audit** ([FINBERT_IMPROVEMENT_ANALYSIS.md](FINBERT_IMPROVEMENT_ANALYSIS.md)).

> **Next Step / Production Implementation:** The recommendations from this audit were implemented—including LoRA fine-tuning, Optuna hyperparameter tuning, Weaviate RAG, data validation, pytest suites, Docker Compose, and GitHub Actions CI—in **[finbert-lora-rag-sentiment](https://github.com/Lewis-Cheng/finbert-lora-rag-sentiment)**.

---

## Key Audit Highlights (`FINBERT_IMPROVEMENT_ANALYSIS.md`)

After executing the baseline notebook and reviewing the full codebase against production ML engineering standards, the audit documents concrete refactoring recommendations across architecture, code quality, testing, MLOps, and deployment:

| Area | Baseline Finding | Recommended Upgrade |
|---|---|---|
| **Architecture** | Monolithic `FinBert` class mixes config, data loading, training, eval, and scheduling | Decompose into `core/`, `data/`, `training/`, `evaluation/`, `inference/`, `utils/` |
| **Configuration** | Hyperparameters hard-coded inside training logic | Externalize via YAML / Hydra / OmegaConf experiment configs |
| **Data Quality** | Minimal validation or leakage checks | Add schema, balance, duplicate, and train/test leakage validators |
| **Testing & CI** | No unit, integration, or regression tests | Add `pytest` suite and automated GitHub Actions CI |
| **Model Efficiency** | Full fine-tuning only | Adopt PEFT / LoRA adapters for fast, low-memory task adaptation |
| **Serving & Ops** | Basic Flask `main.py` server without structured logging or monitoring | Add structured logging, containerization, latency benchmarking, and drift checks |

Read the full 46 KB review in **[FINBERT_IMPROVEMENT_ANALYSIS.md](FINBERT_IMPROVEMENT_ANALYSIS.md)**.

---

## Repository Structure

```text
finbert-sentiment-baseline-audit/
├── FINBERT_IMPROVEMENT_ANALYSIS.md  # Full ML & software architecture review
├── finbert/
│   ├── __init__.py
│   ├── finbert.py                   # Core BERT sentiment classifier & trainer
│   └── utils.py                     # Tokenization, batching & data utilities
├── scripts/
│   ├── datasets.py                  # Dataset helper script
│   └── predict.py                   # CLI batch prediction script
├── notebooks/
│   └── finbert_training.ipynb       # End-to-end training & demo notebook
├── main.py                          # Flask REST API (POST / on port 8080)
├── config.json                      # Model configuration
├── examples.csv / test.txt          # Sample financial sentences
├── environment.yml / Dockerfile     # Reproducible Conda & Docker environments
└── LICENSE                          # Apache License 2.0
```

---

## Quick Start

### Environment Setup
```bash
git clone https://github.com/Lewis-Cheng/finbert-sentiment-baseline-audit.git
cd finbert-sentiment-baseline-audit

conda env create -f environment.yml
conda activate finbert
```

### Batch Sentiment Prediction
```bash
python scripts/predict.py \
  --text_path test.txt \
  --output_dir output/ \
  --model_path ProsusAI/finbert
```

### Run the Flask REST API
```bash
python main.py
# Sends JSON sentiment predictions for POST http://localhost:8080/
```

---

## Attribution & License
The core `finbert/` code, training notebook, and `Dockerfile` originate from **[ProsusAI/finBERT](https://github.com/ProsusAI/finBERT)** (Apache License 2.0, see [LICENSE](LICENSE)). Pre-trained weights (`pytorch_model.bin`, ~438 MB) are excluded from Git and can be loaded directly from Hugging Face (`ProsusAI/finbert`). The architectural audit in `FINBERT_IMPROVEMENT_ANALYSIS.md` was authored by [Lewis Cheng](https://github.com/Lewis-Cheng).
