# -*- coding: utf-8 -*-
"""
Arquitectura modular de Chatbot UNAP (Sistema Inteligente de Consultas Institucionales).

Soporta dos modos de ejecución automáticos:
  - Modo Completo (CUDA / CPU): BETO Fine-tuned + Sentence-BERT + CNN-BiLSTM + TF-IDF+MLP.
  - Modo Ligero (CPU, cero dependencias pesadas): Recuperador híbrido TF-IDF (word + char) + MLP.

Autor: Andersson C. (@thelimmp)
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent.parent

# Stopwords básicas en español (sin depender de descargas externas de NLTK)
STOPWORDS_ES = {
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con",
    "contra", "cual", "cuando", "de", "del", "desde", "donde", "durante", "e",
    "el", "ella", "ellas", "ellos", "en", "entre", "era", "eran", "es", "esa",
    "esas", "ese", "eso", "esos", "esta", "estaba", "estado", "estan", "estar",
    "estas", "este", "esto", "estos", "fue", "fueron", "ha", "han", "hasta",
    "hay", "la", "las", "le", "les", "lo", "los", "mas", "me", "mi", "mis",
    "mucho", "muy", "nada", "ni", "no", "nos", "o", "os", "otra", "otras",
    "otro", "otros", "para", "pero", "poco", "por", "porque", "que", "quien",
    "quienes", "se", "sea", "ser", "si", "sin", "sobre", "somos", "son", "soy",
    "su", "sus", "te", "tiene", "tienen", "todo", "todos", "tu", "tus", "un",
    "una", "unas", "uno", "unos", "y", "ya",
}


def obtener_dispositivo_cuda() -> Tuple[Any, Dict[str, str]]:
    """Detecta la GPU CUDA disponible o devuelve información de modo CPU ligero."""
    if not TORCH_AVAILABLE:
        return "cpu", {
            "device": "cpu",
            "cuda_disponible": "False",
            "pytorch_version": "N/A",
            "cuda_version": "N/A",
            "gpu_nombre": "CPU (Modo Ligero)",
            "vram_gb": "N/A",
        }

    usa_cuda = bool(torch.cuda.is_available())
    device = torch.device("cuda" if usa_cuda else "cpu")
    info = {
        "device": str(device),
        "cuda_disponible": str(usa_cuda),
        "pytorch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda or "N/A"),
        "gpu_nombre": torch.cuda.get_device_name(0) if usa_cuda else "CPU",
        "vram_gb": (
            f"{torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB"
            if usa_cuda
            else "N/A"
        ),
    }
    return device, info


def limpiar_texto_pln(texto: str, quitar_stopwords: bool = True) -> str:
    """Normaliza texto en español para TF-IDF+MLP y CNN-BiLSTM."""
    texto = str(texto).lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    texto = re.sub(r"[^a-z0-9ñ\s]", " ", texto)
    tokens = [t for t in texto.split() if len(t) > 1]
    if quitar_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS_ES]
    return " ".join(tokens)


# =============================================================================
# MODELO BASE: TF-IDF + MLP
# =============================================================================
def construir_pipeline_tfidf_mlp(random_state: int = 42) -> Pipeline:
    """Construye el pipeline TF-IDF (1-2 gramas) + MLPClassifier (128-64)."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=15000,
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    solver="adam",
                    alpha=1e-4,
                    learning_rate_init=1e-3,
                    max_iter=300,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=15,
                    random_state=random_state,
                ),
            ),
        ]
    )


# =============================================================================
# VOCABULARIO Y MODELO HÍBRIDO: CNN-BiLSTM CON ATENCIÓN (PYTORCH OPCIONAL)
# =============================================================================
class VocabularioTexto:
    """Vocabulario simple basado en palabras para el modelo híbrido CNN-BiLSTM."""

    def __init__(self, max_vocab: int = 8000, min_freq: int = 1):
        self.max_vocab = max_vocab
        self.min_freq = min_freq
        self.pad_idx = 0
        self.unk_idx = 1
        self.word2idx: Dict[str, int] = {"<PAD>": 0, "<UNK>": 1}

    def fit(self, textos: List[str]) -> "VocabularioTexto":
        freq: Dict[str, int] = {}
        for t in textos:
            for tok in t.split():
                freq[tok] = freq.get(tok, 0) + 1
        ordenados = sorted(
            [(w, c) for w, c in freq.items() if c >= self.min_freq],
            key=lambda x: (-x[1], x[0]),
        )
        for w, _ in ordenados[: self.max_vocab - 2]:
            if w not in self.word2idx:
                self.word2idx[w] = len(self.word2idx)
        return self

    def encode(self, texto: str, max_len: int = 40) -> List[int]:
        ids = [self.word2idx.get(tok, self.unk_idx) for tok in texto.split()[:max_len]]
        if len(ids) < max_len:
            ids.extend([self.pad_idx] * (max_len - len(ids)))
        return ids

    def to_dict(self) -> Dict[str, Any]:
        return {"word2idx": self.word2idx, "max_vocab": self.max_vocab, "min_freq": self.min_freq}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VocabularioTexto":
        obj = cls(max_vocab=data["max_vocab"], min_freq=data["min_freq"])
        obj.word2idx = data["word2idx"]
        return obj


if TORCH_AVAILABLE:

    class ClasificadorCNNBiLSTMAtencion(nn.Module):
        """
        Arquitectura híbrida CNN-BiLSTM con mecanismo de atención:
        - Embedding -> Conv1D (n-gramas locales) -> BiLSTM -> Atención aditiva -> Denso.
        """

        def __init__(
            self,
            vocab_size: int,
            num_classes: int = 7,
            embed_dim: int = 128,
            conv_filters: int = 128,
            lstm_hidden: int = 64,
            dropout: float = 0.35,
        ):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.conv1d = nn.Conv1d(
                in_channels=embed_dim,
                out_channels=conv_filters,
                kernel_size=3,
                padding=1,
            )
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(dropout)
            self.bilstm = nn.LSTM(
                input_size=conv_filters,
                hidden_size=lstm_hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.atencion = nn.Linear(lstm_hidden * 2, 1)
            self.fc = nn.Linear(lstm_hidden * 2, num_classes)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            mask = (input_ids != 0).float()
            emb = self.dropout(self.embedding(input_ids))
            conv_out = self.relu(self.conv1d(emb.transpose(1, 2))).transpose(1, 2)
            conv_out = self.dropout(conv_out)
            lstm_out, _ = self.bilstm(conv_out)

            attn_logits = self.atencion(lstm_out).squeeze(-1)
            attn_logits = attn_logits.masked_fill(mask == 0, -1e4)
            attn_weights = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)
            contexto = torch.sum(lstm_out * attn_weights, dim=1)
            return self.fc(self.dropout(contexto))

else:

    class ClasificadorCNNBiLSTMAtencion:  # type: ignore[no-redef]
        """Stub informativo cuando PyTorch no está instalado en el entorno."""

        def __init__(self, *args: Any, **kwargs: Any):
            raise RuntimeError(
                "PyTorch no está instalado. Instala `requirements-gpu.txt` para usar CNN-BiLSTM."
            )


# =============================================================================
# ESTRUCTURA DE RESPUESTA UNIFICADA
# =============================================================================
@dataclass
class ResultadoChatbot:
    consulta: str
    en_dominio: bool
    categoria_id: int
    categoria: str
    perfil_detectado: str
    confianza_intencion: float
    similitud_semantica: float
    score_integrado: float
    doc_id: Optional[str]
    titulo_documento: Optional[str]
    respuesta: str
    fuente_oficial: Optional[str]
    oficina_derivacion: str
    top_candidatos: List[Dict[str, Any]]
    latencia_ms: float
    modo_motor: str = "completo"


def _respuesta_fuera_dominio(
    consulta: str,
    pred_id: int,
    perfil_detectado: str,
    conf_intencion: float,
    mejor: Dict[str, Any],
    candidatos: List[Dict[str, Any]],
    latencia_ms: float,
    modo_motor: str,
) -> ResultadoChatbot:
    return ResultadoChatbot(
        consulta=consulta,
        en_dominio=False,
        categoria_id=pred_id,
        categoria="Fuera de dominio / Baja confianza",
        perfil_detectado=perfil_detectado,
        confianza_intencion=conf_intencion,
        similitud_semantica=mejor["similitud"],
        score_integrado=mejor["score"],
        doc_id=None,
        titulo_documento=None,
        respuesta=(
            "No encontré información institucional verificada con suficiente certeza "
            "para responder esa consulta en la base normativa de la UNA Puno. "
            "Para evitar respuestas imprecisas, te recomiendo consultar directamente "
            "en el portal oficial (www.unap.edu.pe) o en Mesa de Partes / Dirección de Escuela."
        ),
        fuente_oficial=None,
        oficina_derivacion="Portal Oficial UNA Puno (unap.edu.pe) / Mesa de Partes",
        top_candidatos=candidatos,
        latencia_ms=latencia_ms,
        modo_motor=modo_motor,
    )


# =============================================================================
# MOTOR 1 (COMPLETO): BETO + SENTENCE-BERT
# =============================================================================
class MotorChatbotSemanticoUNA:
    """
    Integra en un único flujo:
      1. Clasificador BETO -> probabilidad por intención (7 categorías).
      2. Sentence-BERT multilingüe -> similitud coseno con los 42 documentos UNA Puno.
      3. Fusión ponderada (alpha * similitud + beta * prob_BETO) + filtro de perfil opcional.
      4. Control anti-alucinación mediante umbral theta sobre similitud semántica.
    """

    def __init__(
        self,
        beto_model: Any,
        beto_tokenizer: Any,
        sbert_model: Any,
        documentos: List[Dict[str, Any]],
        categorias: Dict[int, Dict[str, str]],
        device: Any,
        alpha_semantica: float = 0.80,
        beta_intencion: float = 0.20,
        umbral_confianza: float = 0.30,
        max_len_beto: int = 64,
    ):
        self.modo = "completo"
        self.beto_model = beto_model.to(device).eval()
        self.beto_tokenizer = beto_tokenizer
        self.sbert_model = sbert_model
        self.documentos = documentos
        self.categorias = {int(k): v for k, v in categorias.items()}
        self.device = device
        self.alpha_semantica = float(alpha_semantica)
        self.beta_intencion = float(beta_intencion)
        self.umbral_confianza = float(umbral_confianza)
        self.max_len_beto = int(max_len_beto)

        textos_kb = [
            f"{d['categoria']} ({d['perfil']}): {d['titulo']}. {d['contenido']}"
            for d in self.documentos
        ]
        self.kb_embeddings = self.sbert_model.encode(
            textos_kb,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def predecir_intencion_beto(self, consulta: str) -> Tuple[int, np.ndarray]:
        with torch.no_grad():
            enc = self.beto_tokenizer(
                consulta,
                truncation=True,
                max_length=self.max_len_beto,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.beto_model(**enc).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return int(np.argmax(probs)), probs

    def consultar(
        self,
        consulta: str,
        perfil_filtro: Optional[str] = None,
        top_k: int = 3,
    ) -> ResultadoChatbot:
        t0 = time.perf_counter()

        pred_id, probs_beto = self.predecir_intencion_beto(consulta)
        conf_beto = float(probs_beto[pred_id])
        cat_info = self.categorias[pred_id]

        q_emb = self.sbert_model.encode(
            [consulta],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        similitudes = np.dot(self.kb_embeddings, q_emb)

        candidatos: List[Dict[str, Any]] = []
        for idx, doc in enumerate(self.documentos):
            sim = float(similitudes[idx])
            prob_cat_doc = float(probs_beto[int(doc["categoria_id"])])
            score = self.alpha_semantica * sim + self.beta_intencion * prob_cat_doc
            if perfil_filtro and perfil_filtro != "Todos":
                if doc["perfil"].lower() == perfil_filtro.lower():
                    score += 0.05
            candidatos.append(
                {
                    "doc_id": doc["doc_id"],
                    "titulo": doc["titulo"],
                    "categoria_id": int(doc["categoria_id"]),
                    "categoria": doc["categoria"],
                    "perfil": doc["perfil"],
                    "similitud": sim,
                    "prob_beto": prob_cat_doc,
                    "prob_intencion": prob_cat_doc,
                    "score": score,
                    "contenido": doc["contenido"],
                    "fuente_oficial": doc["fuente_oficial"],
                    "oficina_derivacion": doc["oficina_derivacion"],
                }
            )

        candidatos.sort(key=lambda x: x["score"], reverse=True)
        mejor = candidatos[0]
        latencia_ms = (time.perf_counter() - t0) * 1000.0

        if mejor["similitud"] < self.umbral_confianza:
            return _respuesta_fuera_dominio(
                consulta=consulta,
                pred_id=pred_id,
                perfil_detectado=cat_info["perfil"],
                conf_intencion=conf_beto,
                mejor=mejor,
                candidatos=candidatos[:top_k],
                latencia_ms=latencia_ms,
                modo_motor=self.modo,
            )

        return ResultadoChatbot(
            consulta=consulta,
            en_dominio=True,
            categoria_id=mejor["categoria_id"],
            categoria=mejor["categoria"],
            perfil_detectado=mejor["perfil"],
            confianza_intencion=conf_beto,
            similitud_semantica=mejor["similitud"],
            score_integrado=mejor["score"],
            doc_id=mejor["doc_id"],
            titulo_documento=mejor["titulo"],
            respuesta=mejor["contenido"],
            fuente_oficial=mejor["fuente_oficial"],
            oficina_derivacion=mejor["oficina_derivacion"],
            top_candidatos=candidatos[:top_k],
            latencia_ms=latencia_ms,
            modo_motor=self.modo,
        )


# =============================================================================
# MOTOR 2 (FALLBACK LIGERO): TF-IDF HÍBRIDO (WORD + CHAR) + MLP
# =============================================================================
class MotorChatbotLigero:
    """
    Motor de recuperación híbrida ligero (CPU, sin PyTorch ni pesos de 429 MB):
      1. Clasificador TF-IDF + MLP entrenado -> probabilidad por intención (7 categorías).
      2. Recuperación coseno combinando TF-IDF de palabras (1-2 gramas) y subpalabras (char_wb 3-5).
      3. Fusión ponderada (alpha * sim_cal + beta * prob_MLP) + umbral anti-alucinación.
    """

    def __init__(
        self,
        pipe_mlp: Pipeline,
        documentos: List[Dict[str, Any]],
        categorias: Dict[int, Dict[str, str]],
        alpha_semantica: float = 0.80,
        beta_intencion: float = 0.20,
        umbral_confianza: float = 0.30,
    ):
        self.modo = "ligero"
        self.pipe_mlp = pipe_mlp
        self.documentos = documentos
        self.categorias = {int(k): v for k, v in categorias.items()}
        self.alpha_semantica = float(alpha_semantica)
        self.beta_intencion = float(beta_intencion)
        self.umbral_confianza = float(umbral_confianza)

        raw_texts = [
            f"{d['categoria']} {d['perfil']} {d['titulo']} {d['contenido']}"
            for d in self.documentos
        ]
        norm_texts = [limpiar_texto_pln(t, quitar_stopwords=True) for t in raw_texts]

        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=1,
        )
        self.kb_word = self.word_vec.fit_transform(norm_texts)
        self.kb_char = self.char_vec.fit_transform(norm_texts)

    def predecir_intencion_mlp(self, consulta: str) -> Tuple[int, np.ndarray]:
        limpio = limpiar_texto_pln(consulta, quitar_stopwords=True)
        probs = self.pipe_mlp.predict_proba([limpio])[0]
        return int(np.argmax(probs)), probs

    def consultar(
        self,
        consulta: str,
        perfil_filtro: Optional[str] = None,
        top_k: int = 3,
    ) -> ResultadoChatbot:
        t0 = time.perf_counter()
        limpio = limpiar_texto_pln(consulta, quitar_stopwords=True)

        pred_id, probs_mlp = self.predecir_intencion_mlp(consulta)
        conf_mlp = float(probs_mlp[pred_id])
        cat_info = self.categorias[pred_id]

        q_word = self.word_vec.transform([limpio])
        q_char = self.char_vec.transform([limpio])
        sim_word = (self.kb_word @ q_word.T).toarray().ravel()
        sim_char = (self.kb_char @ q_char.T).toarray().ravel()
        sim_raw = 0.55 * sim_word + 0.45 * sim_char
        sim_cal = np.clip(sim_raw * 2.2, 0.0, 1.0)

        candidatos: List[Dict[str, Any]] = []
        for idx, doc in enumerate(self.documentos):
            sim = float(sim_cal[idx])
            prob_cat_doc = float(probs_mlp[int(doc["categoria_id"])])
            score = self.alpha_semantica * sim + self.beta_intencion * prob_cat_doc
            if perfil_filtro and perfil_filtro != "Todos":
                if doc["perfil"].lower() == perfil_filtro.lower():
                    score += 0.05
            candidatos.append(
                {
                    "doc_id": doc["doc_id"],
                    "titulo": doc["titulo"],
                    "categoria_id": int(doc["categoria_id"]),
                    "categoria": doc["categoria"],
                    "perfil": doc["perfil"],
                    "similitud": sim,
                    "prob_beto": prob_cat_doc,
                    "prob_intencion": prob_cat_doc,
                    "score": score,
                    "contenido": doc["contenido"],
                    "fuente_oficial": doc["fuente_oficial"],
                    "oficina_derivacion": doc["oficina_derivacion"],
                }
            )

        candidatos.sort(key=lambda x: x["score"], reverse=True)
        mejor = candidatos[0]
        latencia_ms = (time.perf_counter() - t0) * 1000.0

        if mejor["similitud"] < self.umbral_confianza:
            return _respuesta_fuera_dominio(
                consulta=consulta,
                pred_id=pred_id,
                perfil_detectado=cat_info["perfil"],
                conf_intencion=conf_mlp,
                mejor=mejor,
                candidatos=candidatos[:top_k],
                latencia_ms=latencia_ms,
                modo_motor=self.modo,
            )

        return ResultadoChatbot(
            consulta=consulta,
            en_dominio=True,
            categoria_id=mejor["categoria_id"],
            categoria=mejor["categoria"],
            perfil_detectado=mejor["perfil"],
            confianza_intencion=conf_mlp,
            similitud_semantica=mejor["similitud"],
            score_integrado=mejor["score"],
            doc_id=mejor["doc_id"],
            titulo_documento=mejor["titulo"],
            respuesta=mejor["contenido"],
            fuente_oficial=mejor["fuente_oficial"],
            oficina_derivacion=mejor["oficina_derivacion"],
            top_candidatos=candidatos[:top_k],
            latencia_ms=latencia_ms,
            modo_motor=self.modo,
        )


# =============================================================================
# CARGADOR UNIFICADO Y COMPARADOR EN VIVO
# =============================================================================
def _intentar_cargar_cnn(
    root: Path, categorias: Dict[int, Dict[str, str]], device: Any
) -> Tuple[Any, Optional[VocabularioTexto]]:
    if not TORCH_AVAILABLE:
        return None, None
    vocab_path = root / "modelos" / "vocab_cnn_bilstm.json"
    weights_path = root / "modelos" / "cnn_bilstm_atencion.pt"
    if not (vocab_path.exists() and weights_path.exists()):
        return None, None
    try:
        with open(vocab_path, encoding="utf-8") as f:
            vocab = VocabularioTexto.from_dict(json.load(f))
        model = ClasificadorCNNBiLSTMAtencion(
            vocab_size=len(vocab.word2idx), num_classes=len(categorias)
        ).to(device)
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model.eval()
        return model, vocab
    except Exception:
        return None, None


def detectar_soporte_gpu_beto(base_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Detecta si PyTorch, CUDA y los pesos locales de BETO están disponibles."""
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    beto_weights = (root / "modelos" / "beto_una_puno" / "model.safetensors").exists()
    cuda_ok = bool(TORCH_AVAILABLE and torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "No detectada"
    return {
        "torch": TORCH_AVAILABLE,
        "cuda": cuda_ok,
        "gpu_nombre": gpu_name,
        "beto_weights": beto_weights,
        "completo_disponible": bool(TORCH_AVAILABLE and beto_weights),
    }


def cargar_sistema_chatbot(
    base_dir: Optional[Path] = None,
    prefer_full: bool = True,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """
    Carga el sistema completo (BETO + Sentence-BERT) si `prefer_full=True` y los pesos
    y librerías están disponibles; en caso contrario inicia en Modo Ligero (TF-IDF + MLP).
    """
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    _, cuda_info = obtener_dispositivo_cuda()
    if TORCH_AVAILABLE:
        use_cuda = bool(prefer_gpu and torch.cuda.is_available())
        device: Any = torch.device("cuda" if use_cuda else "cpu")
    else:
        device = "cpu"

    with open(root / "data" / "diccionario_categorias.json", encoding="utf-8") as f:
        categorias = {int(k): v for k, v in json.load(f).items()}
    with open(root / "data" / "base_conocimiento_una_puno.json", encoding="utf-8") as f:
        documentos = json.load(f)
    with open(root / "modelos" / "config_sistema.json", encoding="utf-8") as f:
        cfg = json.load(f)

    pipe_mlp = joblib.load(root / "modelos" / "pipeline_tfidf_mlp.joblib")
    cnn_model, vocab_cnn = _intentar_cargar_cnn(root, categorias, device) if prefer_full else (None, None)

    res_path = root / "resultados" / "resultados_experimentos.json"
    resultados = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}

    beto_dir = root / cfg["beto_dir"]
    beto_weights = beto_dir / "model.safetensors"
    modo = "ligero"
    motor: Any = None
    motivo_fallback: Optional[str] = None

    if not prefer_full:
        motivo_fallback = "Modo CPU ligero seleccionado manualmente."
    elif TORCH_AVAILABLE and beto_weights.exists():
        try:
            from sentence_transformers import SentenceTransformer
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer_beto = AutoTokenizer.from_pretrained(beto_dir, local_files_only=True)
            try:
                beto_model = (
                    AutoModelForSequenceClassification.from_pretrained(
                        beto_dir, local_files_only=True, use_kernels=False
                    )
                    .to(device)
                    .eval()
                )
            except TypeError:
                beto_model = (
                    AutoModelForSequenceClassification.from_pretrained(
                        beto_dir, local_files_only=True
                    )
                    .to(device)
                    .eval()
                )

            try:
                sbert_model = SentenceTransformer(
                    cfg["sbert_model"],
                    device=str(device),
                    local_files_only=True,
                    model_kwargs={"use_kernels": False},
                )
            except Exception:
                sbert_model = SentenceTransformer(cfg["sbert_model"], device=str(device))

            motor = MotorChatbotSemanticoUNA(
                beto_model=beto_model,
                beto_tokenizer=tokenizer_beto,
                sbert_model=sbert_model,
                documentos=documentos,
                categorias=categorias,
                device=device,
                alpha_semantica=cfg["alpha_semantica"],
                beta_intencion=cfg["beta_intencion"],
                umbral_confianza=cfg["umbral_confianza"],
                max_len_beto=cfg["max_len_beto"],
            )
            modo = "completo"
        except Exception as exc:
            motivo_fallback = str(exc)
    else:
        if not TORCH_AVAILABLE and not beto_weights.exists():
            motivo_fallback = (
                "Faltan PyTorch/Transformers y los pesos BETO (model.safetensors). "
                "Instala `requirements-gpu.txt` y ejecuta `python scripts/descargar_beto.py`."
            )
        elif not TORCH_AVAILABLE:
            motivo_fallback = (
                "PyTorch/Transformers no instalados. Instala `requirements-gpu.txt` "
                "para activar BETO/GPU."
            )
        else:
            motivo_fallback = (
                "Pesos BETO (model.safetensors) no descargados. "
                "Ejecuta `python scripts/descargar_beto.py` para activar el modo completo."
            )

    if motor is None:
        motor = MotorChatbotLigero(
            pipe_mlp=pipe_mlp,
            documentos=documentos,
            categorias=categorias,
            alpha_semantica=cfg["alpha_semantica"],
            beta_intencion=cfg["beta_intencion"],
            umbral_confianza=cfg["umbral_confianza"],
        )

    return {
        "modo": modo,
        "motivo_fallback": motivo_fallback,
        "device": device,
        "cuda_info": cuda_info,
        "categorias": categorias,
        "documentos": documentos,
        "cfg": cfg,
        "motor": motor,
        "pipe_mlp": pipe_mlp,
        "cnn_model": cnn_model,
        "vocab_cnn": vocab_cnn,
        "resultados": resultados,
    }


def comparar_modelos_consulta(texto: str, rec: Dict[str, Any]) -> List[Dict[str, str]]:
    """Clasifica una consulta en vivo con los modelos activos disponibles."""
    cats = rec["categorias"]
    limpio = limpiar_texto_pln(texto)
    filas: List[Dict[str, str]] = []

    p_mlp = rec["pipe_mlp"].predict_proba([limpio])[0]
    id_mlp = int(p_mlp.argmax())
    filas.append(
        {
            "Modelo": "TF-IDF + MLP",
            "Estado": "Activo (CPU)",
            "Categoría predicha": cats[id_mlp]["nombre"],
            "Perfil": cats[id_mlp]["perfil"],
            "Confianza": f"{p_mlp[id_mlp] * 100:.1f} %",
        }
    )

    if rec.get("cnn_model") is not None and rec.get("vocab_cnn") is not None and TORCH_AVAILABLE:
        ids_t = torch.tensor([rec["vocab_cnn"].encode(limpio, 36)], dtype=torch.long).to(
            rec["device"]
        )
        with torch.no_grad():
            p_cnn = torch.softmax(rec["cnn_model"](ids_t), dim=-1).squeeze(0).cpu().numpy()
        id_cnn = int(p_cnn.argmax())
        filas.append(
            {
                "Modelo": "CNN-BiLSTM + Atención",
                "Estado": f"Activo ({str(rec['device']).upper()})",
                "Categoría predicha": cats[id_cnn]["nombre"],
                "Perfil": cats[id_cnn]["perfil"],
                "Confianza": f"{p_cnn[id_cnn] * 100:.1f} %",
            }
        )
    else:
        filas.append(
            {
                "Modelo": "CNN-BiLSTM + Atención",
                "Estado": "Requiere PyTorch",
                "Categoría predicha": "—",
                "Perfil": "—",
                "Confianza": "—",
            }
        )

    if rec.get("modo") == "completo":
        id_beto, p_beto = rec["motor"].predecir_intencion_beto(texto)
        filas.append(
            {
                "Modelo": "BETO Fine-tuned",
                "Estado": f"Activo ({str(rec['device']).upper()})",
                "Categoría predicha": cats[id_beto]["nombre"],
                "Perfil": cats[id_beto]["perfil"],
                "Confianza": f"{p_beto[id_beto] * 100:.1f} %",
            }
        )
    else:
        filas.append(
            {
                "Modelo": "BETO Fine-tuned",
                "Estado": "Opcional (descargar_beto.py)",
                "Categoría predicha": "—",
                "Perfil": "—",
                "Confianza": "—",
            }
        )

    return filas
