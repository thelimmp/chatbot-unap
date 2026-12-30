# Chatbot UNAP — Asistente Semántico Institucional 🤖

[![CI](https://github.com/thelimmp/chatbot-unap/actions/workflows/ci.yml/badge.svg)](https://github.com/thelimmp/chatbot-unap/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Chat%20UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-BETO%20%2B%20SBERT-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)
![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-10B981?style=flat-square)

Asistente semántico institucional para la **UNA Puno** orientado a **Aspirantes, Estudiantes y Docentes**, construido sobre **42 documentos oficiales verificados** y **7 categorías de intención**. Funciona automáticamente en **dos modos**: **Modo Completo (`BETO + Sentence-BERT`, CUDA/CPU)** y **Modo Ligero (`TF-IDF híbrido + MLP`, CPU)** sin requerir GPU ni descargas pesadas para arrancar.

> **📦 Pesos BETO Fine-tuned (`v1.0.0`, 419 MB):** [Releases `v1.0.0`](https://github.com/thelimmp/chatbot-unap/releases/tag/v1.0.0) *(descarga automática con `python scripts/descargar_beto.py`)*

## Características principales

- **Interfaz tipo chat moderna:** entrada fija inferior, tarjetas de inicio rápido, 8 consultas demo, filtro por perfil, sliders en vivo para `θ` (umbral anti-alucinación) y `α` (peso semántico), e interruptores **Modo oscuro/claro** y **Motor GPU / BETO**.
- **Control anti-alucinación:** detecta preguntas fuera de dominio (recetas, deportes, clima, etc.) y deriva a oficinas oficiales en lugar de inventar respuestas.
- **Benchmark interactivo Plotly:** 4 gráficas interactivas comparando modelos, ganancia RAG, calibración del umbral `θ` y latencia CUDA vs. CPU.
- **Base documental buscable:** explora, filtra por perfil/categoría y busca por palabra clave en los **42 documentos verificados** con cita de fuente oficial y oficina.
- **CLI, Docker y fallback automático:** responde desde consola en `~2 ms` (modo ligero) o en `13.64 ms` con GPU CUDA (modo completo).

## Resultados experimentales

### Clasificación de intenciones (7 categorías, 1,050 consultas)

| Modelo | Accuracy (Test) | F1-Macro (Test) | F1 CV 5-Fold | Externo (28) | Entrenamiento |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `TF-IDF + MLP` | 63.33 % | 0.6202 | 0.701 ± 0.130 | 78.57 % | 0.52 s |
| `CNN-BiLSTM + Atención` | 73.33 % | 0.7509 | 0.779 ± 0.059 | 85.71 % | 2.86 s |
| **`BETO Fine-tuned`** | **83.33 %** | **0.8330** | **0.898 ± 0.038** | **96.43 % (27/28)** | 14.57 s |

### Recuperación semántica (RAG) y latencia

| Métrica | SBERT Solo | **SBERT + BETO** |
| :--- | :---: | :---: |
| `Recall@1` | 0.714 | **0.821** |
| `Recall@3` | 0.821 | **0.893** |
| `MRR` | 0.768 | **0.875** |

- **Aceleración GPU:** `BETO` corre **3.7× más rápido** en CUDA (`6.62 ms`) que en CPU (`24.53 ms`); consulta completa en **`13.64 ms`** (RTX 5060).
- **Modo Completo (`θ = 0.30`):** `96.4 %` aceptación en dominio y **`100 %` rechazo fuera de dominio**.
- **Modo Ligero (`TF-IDF Word+Char + MLP`):** `25/28` **`Recall@1`**, `27/28` **`Recall@3`** y `5/7` rechazo fuera de dominio sin PyTorch.

| Comparativa de modelos | Calibración del umbral (`θ`) | Latencia CUDA vs. CPU |
| :---: | :---: | :---: |
| ![Comparativa de modelos](figuras/fig4_comparativa_modelos.png) | ![Calibración de umbral](figuras/fig6_evaluacion_semantica_umbral.png) | ![Latencia CUDA vs CPU](figuras/fig7_latencia_cuda_vs_cpu.png) |

## Inicio rápido

### Opción 1 — Modo Ligero (instantáneo, solo CPU)

```bash
git clone https://github.com/thelimmp/chatbot-unap.git
cd chatbot-unap
pip install -r requirements.txt
streamlit run app_chatbot_una.py
```

### Opción 2 — Modo Completo (`BETO + Sentence-BERT`, CUDA o CPU)

```bash
pip install -r requirements-gpu.txt
python scripts/descargar_beto.py
streamlit run app_chatbot_una.py
```

*(La app detecta `modelos/beto_una_puno/model.safetensors` y activa el **Modo Completo** automáticamente.)*

### Opción 3 — CLI y Docker Compose

```bash
python -m src.cli "¿Cuáles son los requisitos para tramitar el grado de Bachiller?"
python -m src.cli "¿Cómo me inscribo al examen general?" --perfil Aspirante --json
python -m src.cli "¿Cómo preparar ceviche peruano?" --json

# Con Docker
docker compose up --build
```

## Pruebas y CI

```bash
pytest -v
```

Ejecuta **16 pruebas `pytest`** cubriendo limpieza de texto, vocabulario, integridad de los 42 documentos, recuperación en dominio, control anti-alucinación, Recall@3, CLI JSON, detección GPU/CPU y prevención de regresiones de renderizado HTML. GitHub Actions valida los tests, el CLI JSON y `docker compose config --quiet`.

## Estructura del proyecto

```text
chatbot-unap/
├── .github/workflows/ci.yml        # CI (pytest + CLI JSON + Compose)
├── .streamlit/config.toml          # Configuración de tema Streamlit
├── app_chatbot_una.py              # UI principal (Chat, Benchmark, Base Documental)
├── data/                           # 42 docs oficiales, corpus 1,050 y eval RAG
├── figuras/                        # Gráficas experimentales
├── modelos/                        # TF-IDF+MLP, CNN-BiLSTM y config/tokenizer BETO
├── resultados/                     # Métricas experimentales JSON
├── scripts/                        # Generación de corpus, entrenamiento y descarga BETO
├── src/                            # modelos_pln.py (motores duales) y cli.py
├── tests/                          # 16 pruebas pytest
├── Dockerfile
├── docker-compose.yml
├── requirements.txt / requirements-gpu.txt
├── LICENSE
└── README.md
```

## Autor y Licencia

Desarrollado por **Andersson C.** ([@thelimmp](https://github.com/thelimmp)).  
Distribuido bajo la licencia [MIT](LICENSE).
