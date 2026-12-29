# Chatbot UNAP 🤖

[![CI](https://github.com/thelimmp/chatbot-unap/actions/workflows/ci.yml/badge.svg)](https://github.com/thelimmp/chatbot-unap/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Chat%20UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-BETO%20%2B%20SBERT-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)

Semantic institutional assistant for **UNA Puno** serving **Prospective Students (`Aspirante`), Current Students (`Estudiante`), and Faculty (`Docente`)** across **42 verified regulatory documents** and **7 intent categories**.

It runs out of the box in **two automatic modes**:
- **Full Mode (`BETO + Sentence-BERT` on CUDA/CPU):** combines fine-tuned Spanish BERT (`dccuchile/bert-base-spanish-wwm-cased`) with multilingual Sentence-BERT embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) and an anti-hallucination threshold (`θ = 0.30`).
- **Lightweight Mode (`TF-IDF Hybrid + MLP` on CPU):** zero PyTorch required — clones and runs instantly using a word (1–2 gram) + char-wb (3–5 gram) TF-IDF retriever fused with the trained `TF-IDF + MLP` classifier.

**Author:** Andersson C. ([@thelimmp](https://github.com/thelimmp))

---

## Key Features

- **Chat-First Modern UI:** Fixed chat input, starter cards, 8 one-click demo queries, live profile filter, tunable `θ` (anti-hallucination) and `α` (semantic weight) sliders, and **Dark / Light mode toggle**.
- **Anti-Hallucination Guardrail:** Refuses out-of-domain queries (e.g., recipes, sports, weather) and directs users to official university offices instead of fabricating answers.
- **Interactive Model Benchmark:** 4 Plotly charts comparing `TF-IDF + MLP`, `CNN-BiLSTM + Attention`, and `BETO Fine-tuned`, RAG retrieval lift, threshold sweep, and CUDA vs. CPU latency.
- **Searchable Knowledge Base:** Browse, filter, and keyword-search all **42 official documents** with source citations and responsible offices.
- **CLI, Docker & CI:** Query from the terminal (`python -m src.cli`), deploy via Docker Compose or Streamlit Cloud, and validate automatically with `pytest` on GitHub Actions.

---

## Experimental Results

### Intent Classification (7 Categories, 1,050 Queries)

| Model | Test Accuracy | Test F1-Macro | CV 5-Fold F1 | External Set (28) | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `TF-IDF + MLP` | 63.33% | 0.6202 | 0.701 ± 0.130 | 78.57% | 0.52 s |
| `CNN-BiLSTM + Attention` | 73.33% | 0.7509 | 0.779 ± 0.059 | 85.71% | 2.86 s |
| **`BETO Fine-tuned`** | **83.33%** | **0.8330** | **0.898 ± 0.038** | **96.43% (27/28)** | 14.57 s |

### Semantic Retrieval (RAG) & Latency

| Metric | SBERT Only | **SBERT + BETO** |
| :--- | :---: | :---: |
| `Recall@1` | 0.714 | **0.821** |
| `Recall@3` | 0.821 | **0.893** |
| `MRR` | 0.768 | **0.875** |

- **GPU Acceleration:** `BETO` runs **3.7× faster** on CUDA (`6.62 ms`) vs CPU (`24.53 ms`). Full end-to-end query latency: **`13.64 ms`** on RTX 5060.
- **Anti-Hallucination Calibration (`θ = 0.30`):** 96.4% in-domain acceptance / **100% out-of-domain rejection** in Full Mode (`BETO + SBERT`).
- **Lightweight Fallback (`TF-IDF Word+Char + MLP`):** 25/28 **`Recall@1`**, 27/28 **`Recall@3`**, and 5/7 out-of-domain rejection at `θ = 0.30` — zero GPU required.

| Model Comparison | Threshold Calibration (`θ`) | CUDA vs. CPU Latency |
| :---: | :---: | :---: |
| ![Model comparison](figuras/fig4_comparativa_modelos.png) | ![Threshold calibration](figuras/fig6_evaluacion_semantica_umbral.png) | ![Latency](figuras/fig7_latencia_cuda_vs_cpu.png) |

---

## Quick Start

### Option A: Lightweight Mode (Instant, CPU Only)

```bash
git clone https://github.com/thelimmp/chatbot-unap.git
cd chatbot-unap
pip install -r requirements.txt
streamlit run app_chatbot_una.py
```

### Option B: Full Mode (`BETO Fine-tuned` + `Sentence-BERT`, CUDA or CPU)

The 429 MB `model.safetensors` weights are hosted in [GitHub Releases `v1.0.0`](https://github.com/thelimmp/chatbot-unap/releases/tag/v1.0.0) so the Git repository stays fast and clean:

```bash
pip install -r requirements-gpu.txt
python scripts/descargar_beto.py
streamlit run app_chatbot_una.py
```

The app automatically detects `modelos/beto_una_puno/model.safetensors` and activates **Full Mode**.

### CLI Usage

```bash
# Verified institutional answer
python -m src.cli "¿Cuáles son los requisitos para tramitar el grado de Bachiller?"

# Filter by profile + JSON output
python -m src.cli "¿Cómo me inscribo al examen general?" --perfil Aspirante --json

# Test anti-hallucination guardrail
python -m src.cli "¿Cómo preparar ceviche peruano?" --json
```

### Docker Compose

```bash
docker compose up --build
```

### Tests

```bash
pytest -v
```

---

## Repository Structure

```text
chatbot-unap/
├── .github/workflows/ci.yml        # GitHub Actions CI (pytest + CLI + Compose)
├── .streamlit/config.toml          # Streamlit dark-base theme configuration
├── app_chatbot_una.py              # Main Streamlit UI (Chat, Benchmark, Knowledge Base)
├── data/                           # 42-doc KB, 1,050-query corpus, RAG eval set
├── figuras/                        # Experiment figures
├── modelos/
│   ├── pipeline_tfidf_mlp.joblib   # Trained TF-IDF + MLP baseline (CPU)
│   ├── cnn_bilstm_atencion.pt      # Trained CNN-BiLSTM + Attention weights (PyTorch)
│   └── beto_una_puno/              # BETO config/tokenizer (+ downloaded model.safetensors)
├── resultados/                     # Experimental metrics JSON
├── scripts/
│   ├── crear_corpus_una_puno.py    # Corpus generator
│   ├── entrenar_y_evaluar.py       # Full training & evaluation pipeline
│   └── descargar_beto.py           # Optional downloader for 429 MB BETO weights
├── src/
│   ├── modelos_pln.py              # Unified loader, BETO+SBERT & Lightweight engines
│   └── cli.py                      # Command-line query interface
├── tests/                          # pytest suite
├── Dockerfile
├── docker-compose.yml
├── LICENSE
├── requirements.txt
└── requirements-gpu.txt
```

---

## Resumen en Español

Asistente semántico institucional para la **UNA Puno** que atiende consultas de **Aspirantes, Estudiantes y Docentes** sobre **42 documentos oficiales**. Funciona al instante en **Modo Ligero** (recuperador híbrido TF-IDF + MLP en CPU, sin GPU) y desbloquea el **Modo Completo** (`BETO Fine-tuned + Sentence-BERT`, **96.4% externo**, **0.898 F1 CV**) descargando los pesos de 429 MB desde **GitHub Releases `v1.0.0`** con `python scripts/descargar_beto.py`. Incluye UI moderna con **modo oscuro/claro**, gráficas interactivas Plotly, buscador documental, control anti-alucinación, CLI, Docker, `pytest` y CI.

---

## License

Released under the [MIT License](LICENSE) by **Andersson C.** (`@thelimmp`).
