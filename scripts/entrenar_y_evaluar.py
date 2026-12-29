# -*- coding: utf-8 -*-
"""
Script maestro de entrenamiento, validación cruzada, evaluación RAG/semántica
y generación de figuras en alta resolución para el proyecto final de PLN (Unidad 2).

Ejecuta sobre GPU CUDA (PyTorch) los modelos:
  1. Línea base Unidad 1: TF-IDF (1-2 gramas) + MLP (128-64)
  2. Modelo Unidad 2 (Sem. 10-11): CNN-BiLSTM con Mecanismo de Atención (PyTorch CUDA)
  3. Modelo Unidad 2 (Sem. 12): Fine-tuning de BETO (dccuchile/bert-base-spanish-wwm-cased) (CUDA)
  4. Motor Integrado Unidad 2 (Sem. 14-16): BETO + Sentence-BERT multilingüe + Umbral Anti-alucinación
"""

import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.modelos_pln import (
    ClasificadorCNNBiLSTMAtencion,
    MotorChatbotSemanticoUNA,
    VocabularioTexto,
    construir_pipeline_tfidf_mlp,
    limpiar_texto_pln,
    obtener_dispositivo_cuda,
)

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "modelos"
FIG_DIR = BASE_DIR / "figuras"
RES_DIR = BASE_DIR / "resultados"
for d in (MODEL_DIR, FIG_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
BETO_MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"
SBERT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def fijar_semilla(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# ENTRENAMIENTO DE CNN-BiLSTM CON ATENCIÓN (PYTORCH CUDA)
# =============================================================================
def entrenar_cnn_bilstm(
    X_train_clean,
    y_train,
    X_val_clean,
    y_val,
    device,
    num_classes=7,
    max_len=36,
    epochs=28,
    batch_size=32,
    lr=2e-3,
    weight_decay=1e-2,
    seed=42,
):
    fijar_semilla(seed)
    vocab = VocabularioTexto(max_vocab=6000, min_freq=1).fit(X_train_clean)

    X_tr_ids = torch.tensor([vocab.encode(t, max_len) for t in X_train_clean], dtype=torch.long)
    y_tr_t = torch.tensor(y_train, dtype=torch.long)
    X_va_ids = torch.tensor([vocab.encode(t, max_len) for t in X_val_clean], dtype=torch.long)
    y_va_t = torch.tensor(y_val, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_tr_ids, y_tr_t), batch_size=batch_size, shuffle=True)

    model = ClasificadorCNNBiLSTMAtencion(
        vocab_size=len(vocab.word2idx),
        num_classes=num_classes,
        embed_dim=128,
        conv_filters=128,
        lstm_hidden=64,
        dropout=0.35,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_f1 = -1.0
    best_state = None
    historial = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item() * bx.size(0)
        tr_loss = loss_sum / len(X_train_clean)

        model.eval()
        with torch.no_grad():
            va_logits = model(X_va_ids.to(device))
            va_loss = criterion(va_logits, y_va_t.to(device)).item()
            va_preds = va_logits.argmax(dim=-1).cpu().numpy()

        va_acc = accuracy_score(y_val, va_preds)
        va_f1 = f1_score(y_val, va_preds, average="macro")
        historial["epoch"].append(ep)
        historial["train_loss"].append(round(tr_loss, 4))
        historial["val_loss"].append(round(va_loss, 4))
        historial["val_acc"].append(round(va_acc, 4))
        historial["val_f1"].append(round(va_f1, 4))

        if va_f1 > best_f1:
            best_f1 = va_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    tiempo_seg = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.to(device).eval()
    return model, vocab, historial, tiempo_seg


@torch.no_grad()
def predecir_cnn_bilstm(model, vocab, textos_clean, device, max_len=36):
    model.eval()
    ids = torch.tensor([vocab.encode(t, max_len) for t in textos_clean], dtype=torch.long).to(device)
    logits = model(ids)
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    preds = probs.argmax(axis=-1)
    return preds, probs


# =============================================================================
# ENTRENAMIENTO DE BETO (BERT EN ESPAÑOL - PYTORCH CUDA)
# =============================================================================
def entrenar_beto(
    X_train_raw,
    y_train,
    X_val_raw,
    y_val,
    tokenizer,
    device,
    num_classes=7,
    max_len=64,
    epochs=5,
    batch_size=16,
    lr=3e-5,
    weight_decay=0.01,
    seed=42,
):
    fijar_semilla(seed)
    tr_enc = tokenizer(list(X_train_raw), truncation=True, padding=True, max_length=max_len, return_tensors="pt")
    va_enc = tokenizer(list(X_val_raw), truncation=True, padding=True, max_length=max_len, return_tensors="pt")

    tr_ds = TensorDataset(tr_enc["input_ids"], tr_enc["attention_mask"], torch.tensor(y_train, dtype=torch.long))
    va_ds = TensorDataset(va_enc["input_ids"], va_enc["attention_mask"], torch.tensor(y_val, dtype=torch.long))

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=32, shuffle=False)

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            BETO_MODEL_NAME, num_labels=num_classes, use_kernels=False, local_files_only=True
        ).to(device)
    except Exception:
        model = AutoModelForSequenceClassification.from_pretrained(
            BETO_MODEL_NAME, num_labels=num_classes, use_kernels=False
        ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(tr_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    best_state = None
    historial = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for b_ids, b_mask, b_y in tr_loader:
            b_ids, b_mask, b_y = b_ids.to(device), b_mask.to(device), b_y.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=b_ids, attention_mask=b_mask).logits
                loss = criterion(logits, b_y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            tr_loss_sum += loss.item() * b_ids.size(0)
        tr_loss = tr_loss_sum / len(X_train_raw)

        model.eval()
        va_loss_sum = 0.0
        va_preds = []
        with torch.no_grad():
            for b_ids, b_mask, b_y in va_loader:
                b_ids, b_mask, b_y = b_ids.to(device), b_mask.to(device), b_y.to(device)
                logits = model(input_ids=b_ids, attention_mask=b_mask).logits
                va_loss_sum += criterion(logits, b_y).item() * b_ids.size(0)
                va_preds.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
        va_loss = va_loss_sum / len(X_val_raw)
        va_acc = accuracy_score(y_val, va_preds)
        va_f1 = f1_score(y_val, va_preds, average="macro")

        historial["epoch"].append(ep)
        historial["train_loss"].append(round(tr_loss, 4))
        historial["val_loss"].append(round(va_loss, 4))
        historial["val_acc"].append(round(va_acc, 4))
        historial["val_f1"].append(round(va_f1, 4))

        if va_f1 > best_f1:
            best_f1 = va_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    tiempo_seg = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.to(device).eval()
    return model, historial, tiempo_seg


@torch.no_grad()
def predecir_beto(model, tokenizer, textos_raw, device, max_len=64, batch_size=32):
    model.eval()
    all_probs = []
    for i in range(0, len(textos_raw), batch_size):
        batch = list(textos_raw[i : i + batch_size])
        enc = tokenizer(batch, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
    probs = np.vstack(all_probs)
    preds = probs.argmax(axis=-1)
    return preds, probs


# =============================================================================
# GRÁFICAS PROFESIONALES (300 DPI)
# =============================================================================
def generar_fig1_arquitectura():
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def caja(x, y, w, h, titulo, subtexto, fc, ec="#1e3a5f"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.66, titulo, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h * 0.28, subtexto, ha="center", va="center",
                fontsize=8.0, color="#334155")

    # Títulos de columnas IPO
    ax.text(1.3, 4.85, "ENTRADA (Input)", ha="center", fontsize=10.5, fontweight="bold", color="#1d4ed8")
    ax.text(6.6, 4.85, "PROCESO MODULAR PLN EN GPU CUDA (Process)", ha="center", fontsize=10.5, fontweight="bold", color="#047857")
    ax.text(11.9, 4.85, "SALIDA (Output)", ha="center", fontsize=10.5, fontweight="bold", color="#b45309")

    # Entrada
    caja(0.25, 2.0, 2.1, 1.5, "Consulta del Usuario", "Aspirante / Estudiante\no Docente UNA Puno\n(texto natural + perfil)", "#dbeafe", "#2563eb")

    # Rama superior: Clasificación BETO
    caja(3.15, 3.1, 3.1, 1.25, "Módulo 1: Clasificador BETO", "BERT en español (fine-tuned)\n7 intenciones institucionales\n(vs. MLP U1 y CNN-BiLSTM)", "#dcfce7", "#059669")

    # Rama inferior: Búsqueda Semántica SBERT
    caja(3.15, 1.15, 3.1, 1.25, "Módulo 2: Motor Semántico", "Sentence-BERT multilingüe\nSimilitud coseno contra\n42 documentos UNA Puno", "#e0f2fe", "#0284c7")

    # Base de conocimiento
    caja(3.15, 0.1, 3.1, 0.72, "Base Documental UNA Puno", "Reglamentos, TUPA, OBU, VRI, EPIS", "#f1f5f9", "#64748b")

    # Integración + Umbral ético
    caja(7.05, 2.0, 2.95, 1.55, "Módulo 3: Integración\ny Control Ético", "Score = 0.80·Sim + 0.20·P(BETO)\nUmbral anti-alucinación (θ)\nSi Sim < θ → Derivación", "#fef3c7", "#d97706")

    # Salida
    caja(10.75, 2.7, 2.5, 1.35, "Respuesta Verificada", "Respuesta normativa +\nCategoría + Confianza +\nFuente oficial UNA Puno", "#ffedd5", "#ea580c")
    caja(10.75, 1.0, 2.5, 1.2, "Derivación Segura", "Si consulta es ajena o\nSim < θ: no inventa;\nderiva a oficina oficial", "#fee2e2", "#dc2626")

    # Flechas
    kw = dict(arrowstyle="-|>", lw=1.6, color="#334155", mutation_scale=13)
    ax.annotate("", xy=(3.12, 3.72), xytext=(2.4, 2.95), arrowprops=kw)
    ax.annotate("", xy=(3.12, 1.78), xytext=(2.4, 2.55), arrowprops=kw)
    ax.annotate("", xy=(4.7, 1.12), xytext=(4.7, 0.84), arrowprops=kw)
    ax.annotate("", xy=(7.02, 3.05), xytext=(6.28, 3.65), arrowprops=kw)
    ax.annotate("", xy=(7.02, 2.50), xytext=(6.28, 1.85), arrowprops=kw)
    ax.annotate("", xy=(10.72, 3.35), xytext=(10.03, 2.95), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#15803d", mutation_scale=13))
    ax.annotate("", xy=(10.72, 1.65), xytext=(10.03, 2.45), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#dc2626", mutation_scale=13))
    ax.text(10.35, 3.35, "Sim ≥ θ", fontsize=7.8, color="#15803d", fontweight="bold")
    ax.text(10.32, 1.92, "Sim < θ", fontsize=7.8, color="#dc2626", fontweight="bold")

    plt.suptitle("Figura 1. Arquitectura modular IPO e integración de BETO y Sentence-BERT sobre GPU CUDA", fontsize=11.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIG_DIR / "fig1_arquitectura_ipo.png", dpi=300, bbox_inches="tight")
    plt.close()


def generar_fig2_corpus(df, categorias):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    colores_perfil = {"Aspirante": "#2563eb", "Estudiante": "#059669", "Docente": "#d97706"}

    conteos = df.groupby(["label", "categoria", "perfil"]).size().reset_index(name="n").sort_values("label")
    bar_colors = [colores_perfil[p] for p in conteos["perfil"]]
    axes[0].barh(conteos["categoria"], conteos["n"], color=bar_colors, edgecolor="#1e293b", alpha=0.9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Cantidad de consultas")
    axes[0].set_title("Distribución por categoría y perfil de usuario")
    axes[0].set_xlim(0, 185)
    for i, row in enumerate(conteos.itertuples()):
        axes[0].text(row.n + 3, i, f"{row.n} ({row.perfil})", va="center", fontsize=8.5)

    lens = df["consulta"].str.split().str.len()
    sns.histplot(lens, bins=18, kde=True, ax=axes[1], color="#3b82f6", edgecolor="white")
    axes[1].axvline(lens.mean(), color="#dc2626", linestyle="--", lw=1.5, label=f"Media = {lens.mean():.1f} palabras")
    axes[1].set_xlabel("Longitud de la consulta (palabras)")
    axes[1].set_ylabel("Frecuencia")
    axes[1].set_title("Distribución de longitud de consultas")
    axes[1].legend()

    plt.suptitle("Figura 2. Composición del corpus institucional UNA Puno (1 050 consultas, 7 categorías, 3 perfiles)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_distribucion_corpus.png", dpi=300, bbox_inches="tight")
    plt.close()


def generar_fig3_curvas(hist_cnn, hist_beto):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))

    # CNN-BiLSTM
    ax1 = axes[0]
    ax1.plot(hist_cnn["epoch"], hist_cnn["train_loss"], label="Pérdida entrenamiento", color="#2563eb", lw=2)
    ax1.plot(hist_cnn["epoch"], hist_cnn["val_loss"], label="Pérdida validación", color="#f97316", lw=2, linestyle="--")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Pérdida (Cross-Entropy)")
    ax1.set_title("CNN-BiLSTM + Atención (CUDA)")
    ax1.grid(alpha=0.25)
    ax1_r = ax1.twinx()
    ax1_r.plot(hist_cnn["epoch"], hist_cnn["val_f1"], label="F1-macro validación", color="#10b981", lw=2)
    ax1_r.set_ylabel("F1-macro validación", color="#059669")
    ax1_r.set_ylim(0, 1.05)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)

    # BETO
    ax2 = axes[1]
    ax2.plot(hist_beto["epoch"], hist_beto["train_loss"], marker="o", label="Pérdida entrenamiento", color="#2563eb", lw=2)
    ax2.plot(hist_beto["epoch"], hist_beto["val_loss"], marker="s", label="Pérdida validación", color="#f97316", lw=2, linestyle="--")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Pérdida (Cross-Entropy)")
    ax2.set_title("Fine-tuning BETO en español (CUDA)")
    ax2.set_xticks(hist_beto["epoch"])
    ax2.grid(alpha=0.25)
    ax2_r = ax2.twinx()
    ax2_r.plot(hist_beto["epoch"], hist_beto["val_f1"], marker="^", label="F1-macro validación", color="#10b981", lw=2)
    ax2_r.set_ylabel("F1-macro validación", color="#059669")
    ax2_r.set_ylim(0, 1.05)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)

    plt.suptitle("Figura 3. Curvas de aprendizaje y convergencia en GPU CUDA", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_curvas_aprendizaje.png", dpi=300, bbox_inches="tight")
    plt.close()


def generar_fig4_comparativa(res_modelos):
    nombres = ["TF-IDF + MLP\n(Unidad 1)", "CNN-BiLSTM + Atención\n(Unidad 2 - Sem. 10)", "BETO (BERT-es)\n(Unidad 2 - Sem. 12)"]
    claves = ["tfidf_mlp", "cnn_bilstm", "beto"]
    m_acc = [res_modelos[k]["test_accuracy"] for k in claves]
    m_f1 = [res_modelos[k]["test_f1_macro"] for k in claves]
    m_cv = [res_modelos[k]["cv_f1_mean"] for k in claves]
    m_ext = [res_modelos[k]["externo_accuracy"] for k in claves]

    x = np.arange(len(nombres))
    w = 0.19
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    b1 = ax.bar(x - 1.5 * w, m_acc, w, label="Accuracy (Prueba)", color="#2563eb")
    b2 = ax.bar(x - 0.5 * w, m_f1, w, label="F1-macro (Prueba)", color="#059669")
    b3 = ax.bar(x + 0.5 * w, m_cv, w, label="F1-macro (CV 5-fold)", color="#d97706")
    b4 = ax.bar(x + 1.5 * w, m_ext, w, label="Accuracy (Externo inédito)", color="#7c3aed")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.axhline(0.85, color="#dc2626", linestyle="--", lw=1.2, label="Meta experimental (0.85)")
    ax.set_xticks(x)
    ax.set_xticklabels(nombres, fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Puntaje")
    ax.set_title("Figura 4. Comparación de desempeño: Línea Base U1 vs. Arquitecturas Neuronales U2", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", ncol=2, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_comparativa_modelos.png", dpi=300, bbox_inches="tight")
    plt.close()


def generar_fig5_matrices(y_true, preds_mlp, preds_beto, etiquetas_cortas):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    for ax, preds, titulo in [
        (axes[0], preds_mlp, "TF-IDF + MLP (Línea Base Unidad 1)"),
        (axes[1], preds_beto, "BETO Fine-tuned (Unidad 2 - CUDA)"),
    ]:
        cm = confusion_matrix(y_true, preds)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        sns.heatmap(
            cm_norm,
            annot=cm,
            fmt="d",
            cmap="Blues",
            vmin=0,
            vmax=1,
            xticklabels=etiquetas_cortas,
            yticklabels=etiquetas_cortas,
            ax=ax,
            cbar_kws={"label": "Proporción por clase real"},
        )
        ax.set_title(titulo, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Categoría predicha")
        ax.set_ylabel("Categoría real")
        ax.tick_params(axis="x", rotation=30, labelsize=8.5)
        ax.tick_params(axis="y", rotation=0, labelsize=8.5)

    plt.suptitle("Figura 5. Matrices de confusión en el conjunto de prueba (conteos sobre proporción normalizada)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_matriz_confusion_beto.png", dpi=300, bbox_inches="tight")
    plt.close()


def generar_fig6_rag_umbral(rag_solo, rag_integrado, barrido_umbrales, umbral_optimo):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))

    # Izquierda: SBERT solo vs Integrado (BETO + SBERT)
    metricas = ["Recall@1", "Recall@3", "MRR"]
    v_solo = [rag_solo["recall_at_1"], rag_solo["recall_at_3"], rag_solo["mrr"]]
    v_int = [rag_integrado["recall_at_1"], rag_integrado["recall_at_3"], rag_integrado["mrr"]]
    x = np.arange(len(metricas))
    w = 0.32
    b1 = axes[0].bar(x - w / 2, v_solo, w, label="Sentence-BERT solo", color="#64748b")
    b2 = axes[0].bar(x + w / 2, v_int, w, label="Integrado (BETO + Sentence-BERT)", color="#059669")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metricas)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Puntaje")
    axes[0].set_title("Recuperación semántica (28 consultas inéditas)")
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="y", alpha=0.25)

    # Derecha: Umbral anti-alucinación
    ths = [r["umbral"] for r in barrido_umbrales]
    tpr = [r["aceptacion_en_dominio"] for r in barrido_umbrales]
    tnr = [r["rechazo_fuera_dominio"] for r in barrido_umbrales]
    axes[1].plot(ths, tpr, marker="o", lw=2, color="#2563eb", label="Aceptación en dominio (28 consultas)")
    axes[1].plot(ths, tnr, marker="s", lw=2, color="#dc2626", label="Rechazo fuera de dominio (7 consultas)")
    axes[1].axvline(umbral_optimo, color="#059669", linestyle="--", lw=1.6, label=f"Umbral seleccionado (θ = {umbral_optimo:.2f})")
    axes[1].set_xlabel("Umbral de similitud coseno (θ)")
    axes[1].set_ylabel("Tasa")
    axes[1].set_ylim(-0.05, 1.08)
    axes[1].set_title("Control ético anti-alucinación según umbral θ")
    axes[1].legend(loc="lower left", fontsize=8.2)
    axes[1].grid(alpha=0.25)

    plt.suptitle("Figura 6. Evaluación del motor de búsqueda semántica y control anti-alucinación", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_evaluacion_semantica_umbral.png", dpi=300, bbox_inches="tight")
    plt.close()


def generar_fig7_latencia(latencias):
    etiquetas = [
        "TF-IDF + MLP\n(CPU)",
        "CNN-BiLSTM\n(GPU CUDA)",
        "BETO\n(CPU)",
        "BETO\n(GPU CUDA)",
        "Chatbot Integrado\n(BETO+SBERT CUDA)",
    ]
    valores = [
        latencias["mlp_cpu_ms"],
        latencias["cnn_cuda_ms"],
        latencias["beto_cpu_ms"],
        latencias["beto_cuda_ms"],
        latencias["chatbot_cuda_ms"],
    ]
    colores = ["#64748b", "#0ea5e9", "#f97316", "#059669", "#7c3aed"]
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    bars = ax.bar(etiquetas, valores, color=colores, edgecolor="#1e293b", width=0.55)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + max(valores) * 0.02, f"{h:.2f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("Latencia promedio (ms / consulta)")
    ax.set_ylim(0, max(valores) * 1.18)
    speedup = latencias["beto_cpu_ms"] / max(latencias["beto_cuda_ms"], 1e-6)
    ax.set_title(f"Figura 7. Eficiencia operativa y aceleración GPU CUDA (BETO CUDA es {speedup:.1f}× más rápido que CPU)", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig7_latencia_cuda_vs_cpu.png", dpi=300, bbox_inches="tight")
    plt.close()


# =============================================================================
# FLUJO PRINCIPAL
# =============================================================================
def main():
    fijar_semilla(SEED)
    device, cuda_info = obtener_dispositivo_cuda()
    print("=== ENTORNO DE EJECUCIÓN CUDA ===")
    for k, v in cuda_info.items():
        print(f"  {k}: {v}")

    # 1. Cargar datos
    df = pd.read_csv(DATA_DIR / "dataset_consultas_una_puno.csv")
    with open(DATA_DIR / "diccionario_categorias.json", encoding="utf-8") as f:
        categorias = {int(k): v for k, v in json.load(f).items()}
    with open(DATA_DIR / "base_conocimiento_una_puno.json", encoding="utf-8") as f:
        documentos = json.load(f)
    with open(DATA_DIR / "consultas_evaluacion_rag.json", encoding="utf-8") as f:
        eval_rag = json.load(f)

    etiquetas_nombres = [categorias[i]["nombre"] for i in range(len(categorias))]
    etiquetas_cortas = [
        "Admisión",
        "CEPRE/Carreras",
        "Matrícula",
        "Trámites/Grados",
        "Bienestar/Becas",
        "Gestión Docente",
        "Investigación",
    ]

    df["texto_limpio"] = df["consulta"].map(limpiar_texto_pln)
    vocab_antes = len(set(" ".join(df["consulta"].str.lower()).split()))
    vocab_despues = len(set(" ".join(df["texto_limpio"]).split()))
    reduccion_vocab = (1 - vocab_despues / vocab_antes) * 100.0
    print(f"Corpus: {len(df)} consultas | Reducción vocabulario: {reduccion_vocab:.1f}% ({vocab_antes} -> {vocab_despues})")

    # 2. Partición estricta sin fuga de datos (StratifiedGroupKFold por semilla_id)
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(df, df["label"], df["semilla_id"]))
    # Fold 0 -> Test (~20%), Fold 1 -> Validación (~20%), Folds 2-4 -> Entrenamiento (~60%)
    test_idx = folds[0][1]
    val_idx = folds[1][1]
    train_idx = np.concatenate([folds[2][1], folds[3][1], folds[4][1]])

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val = df.iloc[val_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    # Verificar fuga de datos = 0
    inter_tr_te = set(df_train["semilla_id"]).intersection(set(df_test["semilla_id"]))
    inter_tr_va = set(df_train["semilla_id"]).intersection(set(df_val["semilla_id"]))
    assert len(inter_tr_te) == 0 and len(inter_tr_va) == 0, "Error: fuga de semillas detectada"
    print(f"Split sin fuga: Train={len(df_train)}, Val={len(df_val)}, Test={len(df_test)} | Semillas compartidas: 0")

    ext_en_dom = [e for e in eval_rag if e["en_dominio"]]
    ext_X_raw = [e["consulta"] for e in ext_en_dom]
    ext_X_clean = [limpiar_texto_pln(t) for t in ext_X_raw]
    ext_y = np.array([e["categoria_id"] for e in ext_en_dom])

    resultados_modelos = {}

    # =========================================================================
    # MODELO 1: TF-IDF + MLP (UNIDAD 1 - LÍNEA BASE)
    # =========================================================================
    print("\n--- Entrenando Modelo 1: TF-IDF + MLP (Unidad 1) ---")
    t0 = time.perf_counter()
    pipe_mlp = construir_pipeline_tfidf_mlp(SEED)
    pipe_mlp.fit(df_train["texto_limpio"], df_train["label"])
    t_mlp = time.perf_counter() - t0
    joblib.dump(pipe_mlp, MODEL_DIR / "pipeline_tfidf_mlp.joblib")

    va_preds_mlp = pipe_mlp.predict(df_val["texto_limpio"])
    te_preds_mlp = pipe_mlp.predict(df_test["texto_limpio"])
    te_probs_mlp = pipe_mlp.predict_proba(df_test["texto_limpio"])
    ext_preds_mlp = pipe_mlp.predict(ext_X_clean)

    # CV 5-fold StratifiedGroupKFold
    cv_mlp = []
    for f_tr, f_te in folds:
        m = construir_pipeline_tfidf_mlp(SEED)
        m.fit(df.iloc[f_tr]["texto_limpio"], df.iloc[f_tr]["label"])
        p = m.predict(df.iloc[f_te]["texto_limpio"])
        cv_mlp.append(f1_score(df.iloc[f_te]["label"], p, average="macro"))

    resultados_modelos["tfidf_mlp"] = {
        "nombre": "TF-IDF + MLP (Unidad 1)",
        "val_accuracy": round(float(accuracy_score(df_val["label"], va_preds_mlp)), 4),
        "val_f1_macro": round(float(f1_score(df_val["label"], va_preds_mlp, average="macro")), 4),
        "test_accuracy": round(float(accuracy_score(df_test["label"], te_preds_mlp)), 4),
        "test_precision_macro": round(float(precision_score(df_test["label"], te_preds_mlp, average="macro")), 4),
        "test_recall_macro": round(float(recall_score(df_test["label"], te_preds_mlp, average="macro")), 4),
        "test_f1_macro": round(float(f1_score(df_test["label"], te_preds_mlp, average="macro")), 4),
        "test_f1_weighted": round(float(f1_score(df_test["label"], te_preds_mlp, average="weighted")), 4),
        "cv_f1_folds": [round(float(x), 4) for x in cv_mlp],
        "cv_f1_mean": round(float(np.mean(cv_mlp)), 4),
        "cv_f1_std": round(float(np.std(cv_mlp)), 4),
        "externo_accuracy": round(float(accuracy_score(ext_y, ext_preds_mlp)), 4),
        "externo_f1_macro": round(float(f1_score(ext_y, ext_preds_mlp, average="macro")), 4),
        "tiempo_entrenamiento_s": round(t_mlp, 2),
        "vocab_tfidf": int(len(pipe_mlp.named_steps["tfidf"].vocabulary_)),
    }
    print("MLP Test F1-macro:", resultados_modelos["tfidf_mlp"]["test_f1_macro"], "| CV:", resultados_modelos["tfidf_mlp"]["cv_f1_mean"], "| Externo:", resultados_modelos["tfidf_mlp"]["externo_accuracy"])

    # =========================================================================
    # MODELO 2: CNN-BiLSTM + ATENCIÓN (UNIDAD 2 - SEM. 10 y 11, CUDA)
    # =========================================================================
    print("\n--- Entrenando Modelo 2: CNN-BiLSTM + Atención (PyTorch CUDA) ---")
    cnn_model, vocab_cnn, hist_cnn, t_cnn = entrenar_cnn_bilstm(
        df_train["texto_limpio"].tolist(),
        df_train["label"].values,
        df_val["texto_limpio"].tolist(),
        df_val["label"].values,
        device=device,
        num_classes=len(categorias),
    )
    torch.save(cnn_model.state_dict(), MODEL_DIR / "cnn_bilstm_atencion.pt")
    with open(MODEL_DIR / "vocab_cnn_bilstm.json", "w", encoding="utf-8") as f:
        json.dump(vocab_cnn.to_dict(), f, ensure_ascii=False, indent=2)

    va_preds_cnn, _ = predecir_cnn_bilstm(cnn_model, vocab_cnn, df_val["texto_limpio"].tolist(), device)
    te_preds_cnn, _ = predecir_cnn_bilstm(cnn_model, vocab_cnn, df_test["texto_limpio"].tolist(), device)
    ext_preds_cnn, _ = predecir_cnn_bilstm(cnn_model, vocab_cnn, ext_X_clean, device)

    cv_cnn = []
    for idx_f, (f_tr, f_te) in enumerate(folds):
        m_cv, v_cv, _, _ = entrenar_cnn_bilstm(
            df.iloc[f_tr]["texto_limpio"].tolist(),
            df.iloc[f_tr]["label"].values,
            df.iloc[f_te]["texto_limpio"].tolist(),
            df.iloc[f_te]["label"].values,
            device=device,
            num_classes=len(categorias),
            epochs=24,
            seed=SEED + idx_f,
        )
        p_cv, _ = predecir_cnn_bilstm(m_cv, v_cv, df.iloc[f_te]["texto_limpio"].tolist(), device)
        cv_cnn.append(f1_score(df.iloc[f_te]["label"].values, p_cv, average="macro"))

    resultados_modelos["cnn_bilstm"] = {
        "nombre": "CNN-BiLSTM + Atención (Unidad 2)",
        "val_accuracy": round(float(accuracy_score(df_val["label"], va_preds_cnn)), 4),
        "val_f1_macro": round(float(f1_score(df_val["label"], va_preds_cnn, average="macro")), 4),
        "test_accuracy": round(float(accuracy_score(df_test["label"], te_preds_cnn)), 4),
        "test_precision_macro": round(float(precision_score(df_test["label"], te_preds_cnn, average="macro")), 4),
        "test_recall_macro": round(float(recall_score(df_test["label"], te_preds_cnn, average="macro")), 4),
        "test_f1_macro": round(float(f1_score(df_test["label"], te_preds_cnn, average="macro")), 4),
        "test_f1_weighted": round(float(f1_score(df_test["label"], te_preds_cnn, average="weighted")), 4),
        "cv_f1_folds": [round(float(x), 4) for x in cv_cnn],
        "cv_f1_mean": round(float(np.mean(cv_cnn)), 4),
        "cv_f1_std": round(float(np.std(cv_cnn)), 4),
        "externo_accuracy": round(float(accuracy_score(ext_y, ext_preds_cnn)), 4),
        "externo_f1_macro": round(float(f1_score(ext_y, ext_preds_cnn, average="macro")), 4),
        "tiempo_entrenamiento_s": round(t_cnn, 2),
        "vocab_size": len(vocab_cnn.word2idx),
        "parametros_totales": int(sum(p.numel() for p in cnn_model.parameters())),
        "historial": hist_cnn,
    }
    print("CNN-BiLSTM Test F1-macro:", resultados_modelos["cnn_bilstm"]["test_f1_macro"], "| CV:", resultados_modelos["cnn_bilstm"]["cv_f1_mean"], "| Externo:", resultados_modelos["cnn_bilstm"]["externo_accuracy"])

    # =========================================================================
    # MODELO 3: FINE-TUNING DE BETO (BERT EN ESPAÑOL - UNIDAD 2 SEM. 12, CUDA)
    # =========================================================================
    print("\n--- Entrenando Modelo 3: BETO Fine-tuning (PyTorch CUDA) ---")
    try:
        tokenizer_beto = AutoTokenizer.from_pretrained(BETO_MODEL_NAME, local_files_only=True)
    except Exception:
        tokenizer_beto = AutoTokenizer.from_pretrained(BETO_MODEL_NAME)
    beto_model, hist_beto, t_beto = entrenar_beto(
        df_train["consulta"].tolist(),
        df_train["label"].values,
        df_val["consulta"].tolist(),
        df_val["label"].values,
        tokenizer=tokenizer_beto,
        device=device,
        num_classes=len(categorias),
        epochs=5,
        batch_size=16,
        lr=3e-5,
    )
    beto_save_dir = MODEL_DIR / "beto_una_puno"
    beto_model.save_pretrained(beto_save_dir)
    tokenizer_beto.save_pretrained(beto_save_dir)

    va_preds_beto, _ = predecir_beto(beto_model, tokenizer_beto, df_val["consulta"].tolist(), device)
    te_preds_beto, te_probs_beto = predecir_beto(beto_model, tokenizer_beto, df_test["consulta"].tolist(), device)
    ext_preds_beto, ext_probs_beto = predecir_beto(beto_model, tokenizer_beto, ext_X_raw, device)

    # CV 5-fold StratifiedGroupKFold para BETO en CUDA
    print("Ejecutando validación cruzada 5-fold de BETO en CUDA...")
    cv_beto = []
    for idx_f, (f_tr, f_te) in enumerate(folds):
        m_b, _, _ = entrenar_beto(
            df.iloc[f_tr]["consulta"].tolist(),
            df.iloc[f_tr]["label"].values,
            df.iloc[f_te]["consulta"].tolist(),
            df.iloc[f_te]["label"].values,
            tokenizer=tokenizer_beto,
            device=device,
            num_classes=len(categorias),
            epochs=4,
            batch_size=16,
            lr=3e-5,
            seed=SEED + idx_f,
        )
        p_b, _ = predecir_beto(m_b, tokenizer_beto, df.iloc[f_te]["consulta"].tolist(), device)
        cv_beto.append(f1_score(df.iloc[f_te]["label"].values, p_b, average="macro"))
        del m_b
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rep_beto_dict = classification_report(
        df_test["label"], te_preds_beto, target_names=etiquetas_nombres, output_dict=True
    )

    resultados_modelos["beto"] = {
        "nombre": "BETO Fine-tuned (Unidad 2)",
        "modelo_base": BETO_MODEL_NAME,
        "val_accuracy": round(float(accuracy_score(df_val["label"], va_preds_beto)), 4),
        "val_f1_macro": round(float(f1_score(df_val["label"], va_preds_beto, average="macro")), 4),
        "test_accuracy": round(float(accuracy_score(df_test["label"], te_preds_beto)), 4),
        "test_precision_macro": round(float(precision_score(df_test["label"], te_preds_beto, average="macro")), 4),
        "test_recall_macro": round(float(recall_score(df_test["label"], te_preds_beto, average="macro")), 4),
        "test_f1_macro": round(float(f1_score(df_test["label"], te_preds_beto, average="macro")), 4),
        "test_f1_weighted": round(float(f1_score(df_test["label"], te_preds_beto, average="weighted")), 4),
        "cv_f1_folds": [round(float(x), 4) for x in cv_beto],
        "cv_f1_mean": round(float(np.mean(cv_beto)), 4),
        "cv_f1_std": round(float(np.std(cv_beto)), 4),
        "externo_accuracy": round(float(accuracy_score(ext_y, ext_preds_beto)), 4),
        "externo_f1_macro": round(float(f1_score(ext_y, ext_preds_beto, average="macro")), 4),
        "tiempo_entrenamiento_s": round(t_beto, 2),
        "parametros_totales": int(sum(p.numel() for p in beto_model.parameters())),
        "reporte_por_clase": rep_beto_dict,
        "historial": hist_beto,
    }
    print("BETO Test F1-macro:", resultados_modelos["beto"]["test_f1_macro"], "| CV:", resultados_modelos["beto"]["cv_f1_mean"], "| Externo:", resultados_modelos["beto"]["externo_accuracy"])

    # Análisis de errores en el conjunto de prueba (BETO y MLP)
    errores_beto = []
    for i in range(len(df_test)):
        real = int(df_test.loc[i, "label"])
        pred = int(te_preds_beto[i])
        if real != pred:
            errores_beto.append({
                "consulta": df_test.loc[i, "consulta"],
                "real": categorias[real]["nombre"],
                "predicha": categorias[pred]["nombre"],
                "confianza": round(float(te_probs_beto[i, pred]), 4),
            })
    errores_beto.sort(key=lambda x: x["confianza"], reverse=True)

    errores_mlp = []
    for i in range(len(df_test)):
        real = int(df_test.loc[i, "label"])
        pred = int(te_preds_mlp[i])
        if real != pred:
            errores_mlp.append({
                "consulta": df_test.loc[i, "consulta"],
                "real": categorias[real]["nombre"],
                "predicha": categorias[pred]["nombre"],
                "confianza": round(float(te_probs_mlp[i, pred]), 4),
            })
    errores_mlp.sort(key=lambda x: x["confianza"], reverse=True)

    # =========================================================================
    # MÓDULO 2 + 3: MOTOR DE BÚSQUEDA SEMÁNTICA + CONTROL ANTI-ALUCINACIÓN
    # =========================================================================
    print("\n--- Evaluando Motor de Búsqueda Semántica (Sentence-BERT + BETO en CUDA) ---")
    try:
        sbert_model = SentenceTransformer(SBERT_MODEL_NAME, device=str(device), model_kwargs={"use_kernels": False})
    except TypeError:
        sbert_model = SentenceTransformer(SBERT_MODEL_NAME, device=str(device))

    # Motor solo SBERT (beta=0) vs Motor Integrado (alpha=0.80, beta=0.20)
    motor_solo = MotorChatbotSemanticoUNA(
        beto_model, tokenizer_beto, sbert_model, documentos, categorias, device,
        alpha_semantica=1.0, beta_intencion=0.0, umbral_confianza=0.0
    )
    motor_integrado = MotorChatbotSemanticoUNA(
        beto_model, tokenizer_beto, sbert_model, documentos, categorias, device,
        alpha_semantica=0.80, beta_intencion=0.20, umbral_confianza=0.0
    )

    def evaluar_recuperacion(motor, casos):
        r1 = r3 = mrr = 0.0
        detalles = []
        for c in casos:
            res = motor.consultar(c["consulta"], top_k=5)
            ids_top = [cand["doc_id"] for cand in res.top_candidatos]
            esp = c["doc_id_esperado"]
            if esp in ids_top[:1]:
                r1 += 1
            if esp in ids_top[:3]:
                r3 += 1
            if esp in ids_top:
                mrr += 1.0 / (ids_top.index(esp) + 1)
            detalles.append({
                "consulta": c["consulta"],
                "esperado": esp,
                "recuperado_top1": ids_top[0],
                "acierto_top1": ids_top[0] == esp,
                "acierto_top3": esp in ids_top[:3],
                "similitud": round(res.similitud_semantica, 4),
                "confianza_beto": round(res.confianza_intencion, 4),
                "categoria_pred": res.categoria,
            })
        n = len(casos)
        return {
            "recall_at_1": round(r1 / n, 4),
            "recall_at_3": round(r3 / n, 4),
            "mrr": round(mrr / n, 4),
            "detalles": detalles,
        }

    rag_solo = evaluar_recuperacion(motor_solo, ext_en_dom)
    rag_integrado = evaluar_recuperacion(motor_integrado, ext_en_dom)
    print(f"SBERT solo      -> R@1={rag_solo['recall_at_1']}, R@3={rag_solo['recall_at_3']}, MRR={rag_solo['mrr']}")
    print(f"BETO + SBERT    -> R@1={rag_integrado['recall_at_1']}, R@3={rag_integrado['recall_at_3']}, MRR={rag_integrado['mrr']}")

    # Barrido de umbrales anti-alucinación sobre las 35 consultas externas (28 en dominio + 7 fuera)
    sims_todas = []
    for c in eval_rag:
        res = motor_integrado.consultar(c["consulta"], top_k=3)
        sims_todas.append({
            "consulta": c["consulta"],
            "en_dominio": c["en_dominio"],
            "similitud": round(res.similitud_semantica, 4),
            "top1_doc": res.doc_id,
            "categoria_pred": res.categoria,
        })

    barrido_umbrales = []
    for th in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        en_d = [s for s in sims_todas if s["en_dominio"]]
        fuera_d = [s for s in sims_todas if not s["en_dominio"]]
        tpr = sum(s["similitud"] >= th for s in en_d) / len(en_d)
        tnr = sum(s["similitud"] < th for s in fuera_d) / len(fuera_d)
        bal = (tpr + tnr) / 2.0
        barrido_umbrales.append({
            "umbral": th,
            "aceptacion_en_dominio": round(tpr, 4),
            "rechazo_fuera_dominio": round(tnr, 4),
            "exactitud_balanceada": round(bal, 4),
        })

    mejor_th_row = max(barrido_umbrales, key=lambda r: (r["exactitud_balanceada"], r["rechazo_fuera_dominio"]))
    umbral_optimo = mejor_th_row["umbral"]
    print(f"Umbral anti-alucinación óptimo: θ={umbral_optimo} | TPR={mejor_th_row['aceptacion_en_dominio']} | TNR={mejor_th_row['rechazo_fuera_dominio']}")

    # =========================================================================
    # BENCHMARK DE LATENCIA: CPU vs GPU CUDA
    # =========================================================================
    print("\n--- Midiéndo latencia de inferencia (CPU vs GPU CUDA) ---")
    muestra_50 = df_test["consulta"].tolist()[:50]
    muestra_50_clean = df_test["texto_limpio"].tolist()[:50]

    # MLP CPU
    t0 = time.perf_counter()
    for q in muestra_50:
        pipe_mlp.predict([limpiar_texto_pln(q)])
    mlp_cpu_ms = (time.perf_counter() - t0) * 1000.0 / len(muestra_50)

    # CNN-BiLSTM CUDA (warmup + medida)
    for q in muestra_50_clean[:5]:
        predecir_cnn_bilstm(cnn_model, vocab_cnn, [q], device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for q in muestra_50_clean:
        predecir_cnn_bilstm(cnn_model, vocab_cnn, [q], device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    cnn_cuda_ms = (time.perf_counter() - t0) * 1000.0 / len(muestra_50)

    # BETO CUDA
    for q in muestra_50[:5]:
        predecir_beto(beto_model, tokenizer_beto, [q], device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for q in muestra_50:
        predecir_beto(beto_model, tokenizer_beto, [q], device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    beto_cuda_ms = (time.perf_counter() - t0) * 1000.0 / len(muestra_50)

    # Chatbot Integrado CUDA (BETO + SBERT)
    motor_final = MotorChatbotSemanticoUNA(
        beto_model, tokenizer_beto, sbert_model, documentos, categorias, device,
        alpha_semantica=0.80, beta_intencion=0.20, umbral_confianza=umbral_optimo
    )
    for q in muestra_50[:3]:
        motor_final.consultar(q)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for q in muestra_50[:30]:
        motor_final.consultar(q)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    chatbot_cuda_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

    # BETO CPU (20 consultas para medir speedup real CUDA vs CPU)
    beto_cpu = beto_model.to(torch.device("cpu")).eval()
    for q in muestra_50[:2]:
        predecir_beto(beto_cpu, tokenizer_beto, [q], torch.device("cpu"))
    t0 = time.perf_counter()
    for q in muestra_50[:20]:
        predecir_beto(beto_cpu, tokenizer_beto, [q], torch.device("cpu"))
    beto_cpu_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    beto_model.to(device).eval()

    latencias = {
        "mlp_cpu_ms": round(mlp_cpu_ms, 2),
        "cnn_cuda_ms": round(cnn_cuda_ms, 2),
        "beto_cpu_ms": round(beto_cpu_ms, 2),
        "beto_cuda_ms": round(beto_cuda_ms, 2),
        "chatbot_cuda_ms": round(chatbot_cuda_ms, 2),
        "speedup_beto_cuda_vs_cpu": round(beto_cpu_ms / max(beto_cuda_ms, 1e-6), 2),
    }
    print("Latencias (ms/consulta):", latencias)

    # Pruebas demostrativas finales del chatbot integrado (en dominio + fuera de dominio)
    ejemplos_demo = [
        "¿Qué documentos necesito para inscribirme al examen general de admisión?",
        "¿Cuánto dura Ingeniería de Sistemas en la UNA Puno y qué facultad la dicta?",
        "Si jalo un curso por tercera vez, ¿qué significa matrícula condicionada?",
        "¿Cómo saco mi carta de presentación para prácticas preprofesionales en EPIS?",
        "¿Cómo postulo al comedor universitario y qué pide la OBU?",
        "Soy docente y cerré el acta con un error de nota, ¿cómo pido rectificación?",
        "¿Cómo paso mi tesis por Turnitin y la deposito en el Repositorio Institucional?",
        "¿Cuál es la receta del ceviche peruano?",
        "¿A qué hora juega el Real Madrid por la Champions League?",
    ]
    demos_salida = []
    for q in ejemplos_demo:
        r = motor_final.consultar(q)
        demos_salida.append({
            "consulta": q,
            "en_dominio": r.en_dominio,
            "perfil": r.perfil_detectado,
            "categoria": r.categoria,
            "confianza_beto": round(r.confianza_intencion, 4),
            "similitud_sbert": round(r.similitud_semantica, 4),
            "doc_id": r.doc_id,
            "titulo": r.titulo_documento,
            "fuente": r.fuente_oficial,
            "oficina": r.oficina_derivacion,
            "latencia_ms": round(r.latencia_ms, 2),
        })

    # Guardar configuración del motor para Streamlit
    config_sistema = {
        "beto_dir": "modelos/beto_una_puno",
        "sbert_model": SBERT_MODEL_NAME,
        "alpha_semantica": 0.80,
        "beta_intencion": 0.20,
        "umbral_confianza": umbral_optimo,
        "max_len_beto": 64,
    }
    with open(MODEL_DIR / "config_sistema.json", "w", encoding="utf-8") as f:
        json.dump(config_sistema, f, ensure_ascii=False, indent=2)

    # Guardar resumen completo de resultados
    resumen_final = {
        "cuda_info": cuda_info,
        "corpus": {
            "total_consultas": int(len(df)),
            "documentos_kb": int(len(documentos)),
            "categorias": int(len(categorias)),
            "train": int(len(df_train)),
            "val": int(len(df_val)),
            "test": int(len(df_test)),
            "externo_en_dominio": int(len(ext_en_dom)),
            "externo_fuera_dominio": int(len(eval_rag) - len(ext_en_dom)),
            "vocab_antes": int(vocab_antes),
            "vocab_despues": int(vocab_despues),
            "reduccion_vocab_pct": round(reduccion_vocab, 1),
        },
        "modelos": resultados_modelos,
        "errores_beto_test": errores_beto,
        "errores_mlp_test": errores_mlp[:10],
        "rag_sbert_solo": {k: v for k, v in rag_solo.items() if k != "detalles"},
        "rag_integrado": {k: v for k, v in rag_integrado.items() if k != "detalles"},
        "rag_detalles_integrado": rag_integrado["detalles"],
        "barrido_umbrales": barrido_umbrales,
        "umbral_optimo": umbral_optimo,
        "consultas_externas_similitud": sims_todas,
        "latencias": latencias,
        "demos_salida": demos_salida,
    }
    with open(RES_DIR / "resultados_experimentos.json", "w", encoding="utf-8") as f:
        json.dump(resumen_final, f, ensure_ascii=False, indent=2)

    # Generar todas las figuras en alta resolución (300 DPI)
    print("\n--- Generando figuras (300 DPI) ---")
    generar_fig1_arquitectura()
    generar_fig2_corpus(df, categorias)
    generar_fig3_curvas(hist_cnn, hist_beto)
    generar_fig4_comparativa(resultados_modelos)
    generar_fig5_matrices(df_test["label"].values, te_preds_mlp, te_preds_beto, etiquetas_cortas)
    generar_fig6_rag_umbral(rag_solo, rag_integrado, barrido_umbrales, umbral_optimo)
    generar_fig7_latencia(latencias)
    print("Todas las figuras y resultados fueron guardados correctamente.")


if __name__ == "__main__":
    main()
