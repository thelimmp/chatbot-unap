# -*- coding: utf-8 -*-
"""
Chatbot UNAP — Asistente Semántico Institucional
Dark / Light Theme Engine · Chat-first · Benchmark Plotly · Base Documental Buscable

Autor: Andersson C. (@thelimmp)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.modelos_pln import (  # noqa: E402
    cargar_sistema_chatbot,
    comparar_modelos_consulta,
    detectar_soporte_gpu_beto,
)

st.set_page_config(
    page_title="Chatbot UNAP | Asistente Semántico",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Accent colors
C_EMERALD = "#10B981"
C_BLUE = "#3B82F6"
C_CYAN = "#0EA5E9"
C_AMBER = "#F59E0B"
C_ROSE = "#F43F5E"
C_INDIGO = "#818CF8"

BOT_SVG = (
    '<svg viewBox="0 0 88 88" width="74" height="74" xmlns="http://www.w3.org/2000/svg" aria-label="Chatbot UNAP">'
    '<defs>'
    '<linearGradient id="botGrad" x1="0%" y1="0%" x2="100%" y2="100%">'
    '<stop offset="0%" stop-color="#34D399"/>'
    '<stop offset="55%" stop-color="#10B981"/>'
    '<stop offset="100%" stop-color="#0EA5E9"/>'
    '</linearGradient>'
    '<linearGradient id="ringGrad" x1="0%" y1="0%" x2="100%" y2="100%">'
    '<stop offset="0%" stop-color="rgba(52,211,153,0.55)"/>'
    '<stop offset="100%" stop-color="rgba(56,189,248,0.28)"/>'
    '</linearGradient>'
    '</defs>'
    '<circle cx="44" cy="44" r="40" fill="rgba(15,23,42,0.38)" stroke="url(#ringGrad)" stroke-width="1.5"/>'
    '<rect x="20" y="25" width="48" height="36" rx="14" fill="rgba(15,23,42,0.62)" stroke="url(#botGrad)" stroke-width="2.5"/>'
    '<path d="M36 61 L30 70 L46 61" fill="rgba(15,23,42,0.62)" stroke="url(#botGrad)" stroke-width="2.2" stroke-linejoin="round"/>'
    '<circle cx="34" cy="43" r="4" fill="#34D399"/>'
    '<circle cx="54" cy="43" r="4" fill="#38BDF8"/>'
    '<path d="M36 51 C39.5 54 48.5 54 52 51" fill="none" stroke="#E2E8F0" stroke-width="2.2" stroke-linecap="round"/>'
    '<path d="M68 18 L70 23 L75 25 L70 27 L68 32 L66 27 L61 25 L66 23 Z" fill="#34D399"/>'
    '</svg>'
)


# ------------------------------------------------------------------------------
# MOTOR DE TEMAS (MODO OSCURO / MODO CLARO)
# ------------------------------------------------------------------------------
def get_theme(dark: bool) -> dict[str, str]:
    if dark:
        return {
            "name": "dark",
            "bg": "#0B1120",
            "card": "#131C31",
            "card_alt": "#0F172A",
            "sidebar_bg": "linear-gradient(180deg, #070C18 0%, #0F172A 100%)",
            "border": "#24324B",
            "text": "#F1F5F9",
            "text_sec": "#CBD5E1",
            "muted": "#94A3B8",
            "input_bg": "#0F172A",
            "input_border": "#334155",
            "btn_bg": "#1E293B",
            "btn_border": "#334155",
            "btn_hover": "#27354D",
            "hero_bg": "linear-gradient(125deg, #091529 0%, #0F2F3C 52%, #0D5C4D 100%)",
            "hero_border": "rgba(52,211,153,0.38)",
            "resp_ok_bg": "rgba(16,185,129,0.09)",
            "resp_ok_bd": "rgba(52,211,153,0.30)",
            "resp_warn_bg": "rgba(245,158,11,0.10)",
            "resp_warn_bd": "rgba(251,191,36,0.35)",
            "chip_bg": "rgba(59,130,246,0.15)",
            "chip_bd": "rgba(96,165,250,0.32)",
            "chip_tx": "#BFDBFE",
            "src_bg": "rgba(15,23,42,0.55)",
            "popover_bg": "#111827",
            "plotly_template": "plotly_dark",
            "plot_bg": "rgba(19,28,49,0.55)",
            "grid": "#24324B",
            "shadow": "0 8px 24px rgba(0,0,0,0.32)",
        }
    return {
        "name": "light",
        "bg": "#F4F7FB",
        "card": "#FFFFFF",
        "card_alt": "#F8FAFC",
        "sidebar_bg": "linear-gradient(180deg, #0F172A 0%, #1E293B 100%)",
        "border": "#E2E8F0",
        "text": "#0F172A",
        "text_sec": "#334155",
        "muted": "#64748B",
        "input_bg": "#FFFFFF",
        "input_border": "#CBD5E1",
        "btn_bg": "#FFFFFF",
        "btn_border": "#CBD5E1",
        "btn_hover": "#F1F5F9",
        "hero_bg": "linear-gradient(125deg, #0F2447 0%, #114B5F 56%, #0D6E5C 100%)",
        "hero_border": "#0D9488",
        "resp_ok_bg": "#ECFDF5",
        "resp_ok_bd": "#A7F3D0",
        "resp_warn_bg": "#FFFBEB",
        "resp_warn_bd": "#FDE68A",
        "chip_bg": "#EFF6FF",
        "chip_bd": "#BFDBFE",
        "chip_tx": "#1D4ED8",
        "src_bg": "rgba(255,255,255,0.78)",
        "popover_bg": "#FFFFFF",
        "plotly_template": "plotly_white",
        "plot_bg": "rgba(255,255,255,0.92)",
        "grid": "#E2E8F0",
        "shadow": "0 4px 16px rgba(15,23,42,0.06)",
    }


def make_plotly_layout(theme: dict[str, str], **extra: Any) -> dict[str, Any]:
    layout: dict[str, Any] = dict(
        template=theme["plotly_template"],
        font=dict(family="Segoe UI, Inter, sans-serif", color=theme["text"], size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=theme["plot_bg"],
        margin=dict(l=20, r=20, t=50, b=28),
        xaxis=dict(gridcolor=theme["grid"], zerolinecolor=theme["grid"]),
        yaxis=dict(gridcolor=theme["grid"], zerolinecolor=theme["grid"]),
    )
    layout.update(extra)
    return layout


def inyectar_css(t: dict[str, str]) -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {t['bg']};
            color: {t['text']};
        }}
        header[data-testid="stHeader"] {{
            background-color: {t['bg']};
        }}
        .block-container {{
            padding-top: 3.1rem !important;
            padding-bottom: 5.2rem !important;
            max-width: 1240px;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp li, .stApp label,
        .stApp [data-testid="stWidgetLabel"] p,
        .stApp [data-testid="stMarkdownContainer"] p {{
            color: {t['text']};
        }}
        .stApp [data-testid="stCaptionContainer"] p {{
            color: {t['muted']};
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background: {t['sidebar_bg']};
            border-right: 1px solid #1E293B;
        }}
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] .stCaption,
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
            color: #F1F5F9 !important;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: rgba(148,163,184,0.22);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            padding: 0.38rem 0.6rem;
            border-radius: 10px;
            transition: background 0.15s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background: rgba(16,185,129,0.14);
        }}
        section[data-testid="stSidebar"] .stButton > button {{
            background-color: rgba(30,41,59,0.85) !important;
            color: #F1F5F9 !important;
            border: 1px solid rgba(148,163,184,0.25) !important;
            text-align: left !important;
        }}
        section[data-testid="stSidebar"] .stButton > button p {{
            color: #F1F5F9 !important;
        }}
        section[data-testid="stSidebar"] .stButton > button:hover {{
            border-color: {C_EMERALD} !important;
            background-color: rgba(16,185,129,0.16) !important;
        }}

        /* Inputs & Selectbox */
        .stApp .stTextInput input,
        .stApp .stTextArea textarea {{
            background-color: {t['input_bg']} !important;
            color: {t['text']} !important;
            border: 1px solid {t['input_border']} !important;
            border-radius: 10px !important;
        }}
        .stApp div[data-baseweb="select"] > div {{
            background-color: {t['input_bg']} !important;
            border: 1px solid {t['input_border']} !important;
            border-radius: 10px !important;
            color: {t['text']} !important;
        }}
        .stApp div[data-baseweb="select"] span,
        .stApp div[data-baseweb="select"] input,
        .stApp div[data-baseweb="select"] svg {{
            color: {t['text']} !important;
            fill: {t['text']} !important;
        }}
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] ul[role="listbox"] {{
            background-color: {t['popover_bg']} !important;
            border: 1px solid {t['border']} !important;
        }}
        div[data-baseweb="popover"] ul[role="listbox"] li,
        div[data-baseweb="popover"] ul[role="listbox"] li * {{
            color: {t['text']} !important;
        }}

        /* Buttons & Expanders */
        .stApp .stButton > button {{
            border-radius: 12px !important;
            font-weight: 600;
            transition: all 0.15s ease;
        }}
        .stApp .stButton > button[kind="secondary"] {{
            background-color: {t['btn_bg']};
            color: {t['text']};
            border: 1px solid {t['btn_border']};
        }}
        .stApp .stButton > button[kind="secondary"]:hover {{
            background-color: {t['btn_hover']};
            border-color: {C_EMERALD};
            transform: translateY(-1px);
        }}
        .stApp [data-testid="stExpander"] {{
            background-color: {t['card']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
        }}
        .stApp [data-testid="stExpander"] summary,
        .stApp [data-testid="stExpander"] summary span,
        .stApp [data-testid="stExpander"] summary p {{
            color: {t['text']} !important;
        }}

        /* Hero banner */
        .unap-hero {{
            background: {t['hero_bg']};
            border: 1px solid {t['hero_border']};
            border-radius: 18px;
            padding: 18px 24px;
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 18px;
            box-shadow: 0 10px 28px rgba(15,23,42,0.24);
            margin-bottom: 14px;
        }}
        .unap-hero-left {{
            display: flex;
            align-items: center;
            gap: 16px;
        }}
        .unap-hero-title {{
            font-size: 1.50rem;
            font-weight: 800;
            margin: 0;
            color: #FFFFFF !important;
            letter-spacing: -0.01em;
        }}
        .unap-hero-sub {{
            font-size: 0.89rem;
            margin: 4px 0 0 0;
            color: #CBD5E1 !important;
        }}
        .mode-pill-full {{
            background: rgba(16,185,129,0.20);
            border: 1px solid #34D399;
            color: #A7F3D0 !important;
            padding: 7px 14px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            white-space: nowrap;
        }}
        .mode-pill-lite {{
            background: rgba(56,189,248,0.18);
            border: 1px solid #38BDF8;
            color: #BAE6FD !important;
            padding: 7px 14px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            white-space: nowrap;
        }}

        /* Assistant response cards */
        .resp-card {{
            background: {t['resp_ok_bg']};
            border: 1px solid {t['resp_ok_bd']};
            border-left: 4px solid {C_EMERALD};
            border-radius: 14px;
            padding: 15px 18px;
            margin-bottom: 8px;
            box-shadow: {t['shadow']};
        }}
        .resp-card-warn {{
            background: {t['resp_warn_bg']};
            border: 1px solid {t['resp_warn_bd']};
            border-left: 4px solid {C_AMBER};
            border-radius: 14px;
            padding: 15px 18px;
            margin-bottom: 8px;
            box-shadow: {t['shadow']};
        }}
        .resp-badge-ok {{
            display: inline-block;
            background: rgba(16,185,129,0.18);
            color: {C_EMERALD};
            border: 1px solid rgba(16,185,129,0.40);
            border-radius: 999px;
            padding: 2px 10px;
            font-size: 0.74rem;
            font-weight: 700;
            margin-bottom: 6px;
        }}
        .resp-badge-warn {{
            display: inline-block;
            background: rgba(245,158,11,0.18);
            color: {C_AMBER};
            border: 1px solid rgba(245,158,11,0.42);
            border-radius: 999px;
            padding: 2px 10px;
            font-size: 0.74rem;
            font-weight: 700;
            margin-bottom: 6px;
        }}
        .resp-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {t['text']};
            margin: 2px 0 6px 0;
        }}
        .resp-body {{
            font-size: 0.94rem;
            color: {t['text_sec']};
            line-height: 1.56;
            margin: 0 0 10px 0;
        }}
        .meta-strip {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 8px;
            margin-bottom: 8px;
        }}
        .meta-chip {{
            background: {t['chip_bg']};
            border: 1px solid {t['chip_bd']};
            color: {t['chip_tx']};
            border-radius: 8px;
            padding: 4px 10px;
            font-size: 0.77rem;
            font-weight: 600;
        }}
        .source-box {{
            background: {t['src_bg']};
            border-radius: 10px;
            padding: 9px 12px;
            font-size: 0.82rem;
            color: {t['text_sec']};
            margin-top: 6px;
            border: 1px solid {t['border']};
        }}

        /* KPI cards */
        .kpi-card {{
            background: {t['card']};
            border: 1px solid {t['border']};
            border-top: 4px solid var(--accent, {C_EMERALD});
            border-radius: 14px;
            padding: 1rem 1.1rem;
            box-shadow: {t['shadow']};
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.74rem;
            font-weight: 700;
            color: {t['muted']};
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }}
        .kpi-value {{
            font-size: 1.65rem;
            font-weight: 800;
            color: {t['text']};
            line-height: 1.15;
            margin-bottom: 0.2rem;
        }}
        .kpi-delta {{
            font-size: 0.79rem;
            font-weight: 600;
            color: var(--accent, {C_EMERALD});
        }}

        /* Welcome box */
        .welcome-box {{
            text-align: center;
            padding: 18px 12px 10px 12px;
        }}
        .welcome-box h3 {{
            margin-bottom: 4px;
            color: {t['text']};
        }}
        .welcome-box p {{
            color: {t['muted']};
            font-size: 0.93rem;
            margin-bottom: 12px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, delta: str, accent: str = C_EMERALD) -> None:
    html = (
        f'<div class="kpi-card" style="--accent:{accent};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-delta">{delta}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def build_hero_html(rec: dict[str, Any]) -> str:
    if rec["modo"] == "completo":
        cuda_on = str(rec.get("device", "cpu")).startswith("cuda")
        if cuda_on:
            pill = f'<div class="mode-pill-full">⚡ GPU CUDA · BETO + SBERT ({rec["cuda_info"]["gpu_nombre"]})</div>'
        else:
            pill = '<div class="mode-pill-full">🧠 CPU · BETO + SBERT</div>'
    else:
        pill = '<div class="mode-pill-lite">🚀 Modo Ligero · TF-IDF + MLP (CPU)</div>'

    return (
        '<div class="unap-hero">'
        '<div class="unap-hero-left">'
        f'{BOT_SVG}'
        '<div>'
        '<div class="unap-hero-title">Chatbot UNAP · Asistente Semántico</div>'
        '<div class="unap-hero-sub">Aspirantes · Estudiantes · Docentes &nbsp;|&nbsp; Búsqueda Semántica + Control Anti-alucinación</div>'
        '</div>'
        '</div>'
        f'{pill}'
        '</div>'
    )


def render_hero(rec: dict[str, Any]) -> None:
    st.markdown(build_hero_html(rec), unsafe_allow_html=True)


@st.cache_resource(show_spinner="Cargando modelos y base documental de Chatbot UNAP...")
def cargar_recursos(prefer_full: bool = False) -> dict[str, Any]:
    return cargar_sistema_chatbot(BASE_DIR, prefer_full=prefer_full, prefer_gpu=prefer_full)


def render_respuesta_asistente(res: Any, df_comp: pd.DataFrame, umbral_actual: float) -> None:
    if res.en_dominio:
        motor_lbl = "BETO + SBERT" if res.modo_motor == "completo" else "TF-IDF + MLP"
        html = (
            '<div class="resp-card">'
            f'<div class="resp-badge-ok">✅ RESPUESTA VERIFICADA · {res.doc_id} · {motor_lbl}</div>'
            f'<div class="resp-title">{res.titulo_documento}</div>'
            f'<div class="resp-body">{res.respuesta}</div>'
            '<div class="meta-strip">'
            f'<span class="meta-chip">👤 Perfil: {res.perfil_detectado}</span>'
            f'<span class="meta-chip">🏷️ {res.categoria}</span>'
            f'<span class="meta-chip">🎯 Conf. intención: {res.confianza_intencion*100:.1f} %</span>'
            f'<span class="meta-chip">🧭 Similitud: {res.similitud_semantica:.3f}</span>'
            f'<span class="meta-chip">⚡ {res.latencia_ms:.1f} ms</span>'
            '</div>'
            '<div class="source-box">'
            f'📖 <b>Fuente oficial:</b> {res.fuente_oficial}<br/>'
            f'🏛️ <b>Oficina competente:</b> {res.oficina_derivacion}'
            '</div>'
            '</div>'
        )
        st.markdown(html, unsafe_allow_html=True)
    else:
        html = (
            '<div class="resp-card-warn">'
            f'<div class="resp-badge-warn">🛡️ CONTROL ANTI-ALUCINACIÓN ACTIVADO (Sim = {res.similitud_semantica:.3f} &lt; θ = {umbral_actual:.2f})</div>'
            '<div class="resp-title">Consulta fuera de dominio institucional o baja certeza</div>'
            f'<div class="resp-body">{res.respuesta}</div>'
            '<div class="source-box">'
            f'🏛️ <b>Derivación oficial:</b> {res.oficina_derivacion} &nbsp;|&nbsp; ⚡ <b>Latencia:</b> {res.latencia_ms:.1f} ms'
            '</div>'
            '</div>'
        )
        st.markdown(html, unsafe_allow_html=True)

    with st.expander("🔬 Ver comparativa en vivo de modelos y Top-3 documentos candidatos"):
        st.dataframe(df_comp, width="stretch", hide_index=True)
        top_df = pd.DataFrame(
            [
                {
                    "Doc ID": d["doc_id"],
                    "Título": d["titulo"],
                    "Perfil": d["perfil"],
                    "Similitud": round(d["similitud"], 3),
                    "Prob. Intención": round(d.get("prob_intencion", d.get("prob_beto", 0.0)), 3),
                    "Score Integrado": round(d["score"], 3),
                }
                for d in res.top_candidatos
            ]
        )
        st.dataframe(top_df, width="stretch", hide_index=True)


def set_consulta_rapida(pregunta: str) -> None:
    st.session_state["consulta_rapida"] = pregunta
    st.session_state["ir_a_chat"] = True


def limpiar_chat() -> None:
    st.session_state["historial"] = []


def main() -> None:
    st.sidebar.markdown("## 🤖 Chatbot UNAP")
    st.sidebar.caption("NLP • Recuperación Semántica • Anti-alucinación")

    dark_mode = st.sidebar.toggle("🌙 Modo oscuro", value=True, key="dark_mode_toggle")
    hw = detectar_soporte_gpu_beto(BASE_DIR)
    usar_gpu_beto = st.sidebar.toggle(
        "⚡ Motor GPU / BETO",
        value=hw["completo_disponible"],
        key="engine_gpu_toggle",
        help="Activa BETO + Sentence-BERT en GPU CUDA (si está disponible) o corre en Modo Ligero CPU.",
    )
    theme = get_theme(dark_mode)
    inyectar_css(theme)

    rec = cargar_recursos(prefer_full=usar_gpu_beto)
    motor = rec["motor"]

    if usar_gpu_beto and rec["modo"] != "completo":
        st.sidebar.caption(
            "ℹ️ GPU/BETO no disponible en este entorno; usando CPU ligero automáticamente. "
            "Instala `requirements-gpu.txt` y corre `python scripts/descargar_beto.py`."
        )

    render_hero(rec)

    if st.session_state.pop("ir_a_chat", False) or "vista_actual" not in st.session_state:
        st.session_state["vista_actual"] = "💬 1. Chat Asistente"

    vista = st.sidebar.radio(
        "Navegación",
        [
            "💬 1. Chat Asistente",
            "📊 2. Benchmark de Modelos",
            "📚 3. Base Documental (42 docs)",
        ],
        key="vista_actual",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚙️ Configuración del Motor")
    perfil_sel = st.sidebar.selectbox(
        "Filtrar por perfil",
        ["Todos", "Aspirante", "Estudiante", "Docente"],
        key="perfil_filter",
    )
    umbral = st.sidebar.slider(
        "Umbral anti-alucinación (θ)",
        min_value=0.20,
        max_value=0.70,
        value=float(rec["cfg"]["umbral_confianza"]),
        step=0.05,
        key="umbral_slider",
    )
    alpha = st.sidebar.slider(
        "Peso Semántica (α)",
        min_value=0.50,
        max_value=1.00,
        value=float(rec["cfg"]["alpha_semantica"]),
        step=0.05,
        key="alpha_slider",
    )
    motor.umbral_confianza = umbral
    motor.alpha_semantica = alpha
    motor.beta_intencion = round(1.0 - alpha, 2)
    st.sidebar.caption(f"`Score = {alpha:.2f}·Sim + {motor.beta_intencion:.2f}·P(Intención)`")

    st.sidebar.button("🗑️ Limpiar conversación", on_click=limpiar_chat, width="stretch")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🚀 Consultas Rápidas")
    ejemplos_sidebar = [
        ("🎓 Aspirante · Admisión", "¿Qué documentos necesito para inscribirme al examen general de admisión?"),
        ("💻 Aspirante · Sistemas", "¿Cuánto dura Ingeniería de Sistemas en la UNA Puno y qué áreas enseña?"),
        ("📘 Estudiante · Matrícula", "Si jalo un curso por tercera vez, ¿qué es la matrícula condicionada?"),
        ("📜 Estudiante · Bachiller", "¿Cuáles son los requisitos para tramitar el grado de Bachiller?"),
        ("🍽️ Estudiante · Comedor", "¿Cómo postulo al comedor universitario y qué pide Bienestar?"),
        ("👨‍🏫 Docente · Actas", "Soy docente y cerré el acta con un error de nota, ¿cómo pido rectificación?"),
        ("🔬 Docente · Turnitin", "¿Cómo paso una tesis por Turnitin y la subo al Repositorio Institucional?"),
        ("🛡️ Fuera de dominio", "¿Cuál es la receta tradicional para preparar ceviche peruano?"),
    ]
    for idx_sb, (etiqueta, pregunta) in enumerate(ejemplos_sidebar):
        st.sidebar.button(
            etiqueta,
            key=f"sb_q_{idx_sb}",
            on_click=set_consulta_rapida,
            args=(pregunta,),
            width="stretch",
        )

    st.sidebar.markdown("---")
    modo_txt = "Completo (BETO + SBERT)" if rec["modo"] == "completo" else "Ligero (TF-IDF + MLP)"
    tema_txt = "Oscuro" if dark_mode else "Claro"
    st.sidebar.markdown(
        '<div style="background:rgba(255,255,255,0.06); border:1px solid rgba(148,163,184,0.22); '
        'border-radius:12px; padding:0.75rem 0.9rem; font-size:0.78rem; line-height:1.55; color:#E2E8F0;">'
        f'<b>Motor:</b> {modo_txt}<br/>'
        '<b>Corpus:</b> 42 docs · 7 categorías<br/>'
        f'<b>Tema:</b> {tema_txt}<br/>'
        '<hr style="margin:0.4rem 0; border-color:rgba(148,163,184,0.2);"/>'
        '<b>Andersson C.</b> (@thelimmp)'
        '</div>',
        unsafe_allow_html=True,
    )

    # =========================================================================
    # VISTA 1: CHAT ASISTENTE (PRINCIPAL)
    # =========================================================================
    if vista == "💬 1. Chat Asistente":
        if rec["modo"] == "ligero":
            st.caption(
                "ℹ️ Ejecutando en **Modo Ligero** (TF-IDF híbrido + MLP en CPU, respuesta instantánea). "
                "Para activar **BETO Fine-tuned + Sentence-BERT**, ejecuta `python scripts/descargar_beto.py` "
                "e instala `requirements-gpu.txt`."
            )

        if "historial" not in st.session_state:
            st.session_state["historial"] = []

        consulta_input = st.chat_input(
            "Pregunta sobre admisión, CEPRE, matrícula, grados, becas, docencia o repositorio..."
        )
        if "consulta_rapida" in st.session_state:
            consulta_input = st.session_state.pop("consulta_rapida")

        if consulta_input:
            res = motor.consultar(consulta_input, perfil_filtro=perfil_sel, top_k=3)
            df_comp = pd.DataFrame(comparar_modelos_consulta(consulta_input, rec))
            st.session_state["historial"].append((consulta_input, res, df_comp))

        if not st.session_state["historial"]:
            st.markdown(
                '<div class="welcome-box">'
                '<h3>👋 ¿En qué puedo orientarte hoy sobre la UNA Puno?</h3>'
                '<p>Elige una tarjeta de inicio rápido o escribe tu pregunta directamente en la barra inferior.</p>'
                '</div>',
                unsafe_allow_html=True,
            )
            c1, c2, c3, c4 = st.columns(4)
            tarjetas = [
                (c1, "🎓 Aspirante\n\nRequisitos para el examen general de admisión", "¿Qué documentos necesito para inscribirme al examen general de admisión?"),
                (c2, "📘 Estudiante\n\nRequisitos para el grado de Bachiller UNA Puno", "¿Cuáles son los requisitos para tramitar el grado de Bachiller?"),
                (c3, "👨‍🏫 Docente\n\nRectificación de acta cerrada por error", "Soy docente y cerré el acta con un error de nota, ¿cómo pido rectificación?"),
                (c4, "🛡️ Anti-alucinación\n\nProbar pregunta fuera de dominio (ceviche)", "¿Cuál es la receta tradicional para preparar ceviche peruano?"),
            ]
            for idx_w, (col, texto_btn, pregunta) in enumerate(tarjetas):
                col.button(
                    texto_btn,
                    key=f"welcome_card_{idx_w}",
                    on_click=set_consulta_rapida,
                    args=(pregunta,),
                    width="stretch",
                )
        else:
            for q, res, df_comp in st.session_state["historial"]:
                with st.chat_message("user", avatar="🧑"):
                    st.markdown(q)
                with st.chat_message("assistant", avatar="🤖"):
                    render_respuesta_asistente(res, df_comp, motor.umbral_confianza)

    # =========================================================================
    # VISTA 2: BENCHMARK DE MODELOS (4 GRAFICAS INTERACTIVAS PLOTLY)
    # =========================================================================
    elif vista == "📊 2. Benchmark de Modelos":
        st.subheader("📊 Comparativa Experimental de Modelos (Validación Cruzada 5-Fold)")
        resultados = rec.get("resultados", {})
        if not resultados:
            st.warning("No se encontró `resultados/resultados_experimentos.json`.")
            return

        m = resultados["modelos"]
        lat = resultados["latencias"]
        rag_s = resultados["rag_sbert_solo"]
        rag_i = resultados["rag_integrado"]

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi(
                "BETO CV 5-Fold F1",
                f"{m['beto']['cv_f1_mean']:.3f}",
                f"+{(m['beto']['cv_f1_mean'] - m['tfidf_mlp']['cv_f1_mean']) * 100:.1f} pts vs MLP",
                C_EMERALD,
            )
        with k2:
            render_kpi(
                "BETO Externo (28)",
                f"{m['beto']['externo_accuracy'] * 100:.1f} %",
                "27 / 28 aciertos",
                C_BLUE,
            )
        with k3:
            render_kpi(
                "RAG Recall@3",
                f"{rag_i['recall_at_3']:.3f}",
                f"+{(rag_i['recall_at_3'] - rag_s['recall_at_3']) * 100:.1f} pts con BETO",
                C_CYAN,
            )
        with k4:
            render_kpi(
                "Speedup CUDA",
                f"{lat['speedup_beto_cuda_vs_cpu']:.1f}×",
                f"{lat['chatbot_cuda_ms']:.1f} ms / consulta",
                C_AMBER,
            )

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

        labels_limpios = {
            "tfidf_mlp": "TF-IDF + MLP",
            "cnn_bilstm": "CNN-BiLSTM + Atención",
            "beto": "BETO Fine-tuned",
        }
        df_m = pd.DataFrame(
            [
                {
                    "Modelo": labels_limpios[k],
                    "Accuracy (Test)": round(m[k]["test_accuracy"] * 100, 2),
                    "F1-macro (Test)": round(m[k]["test_f1_macro"] * 100, 2),
                    "F1 CV 5-Fold": f"{m[k]['cv_f1_mean']:.3f} ± {m[k]['cv_f1_std']:.3f}",
                    "Accuracy Externo (%)": round(m[k]["externo_accuracy"] * 100, 2),
                    "Entrenamiento (s)": m[k]["tiempo_entrenamiento_s"],
                }
                for k in ("tfidf_mlp", "cnn_bilstm", "beto")
            ]
        )
        st.dataframe(df_m, width="stretch", hide_index=True)

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            rows_cmp = []
            for k in ("tfidf_mlp", "cnn_bilstm", "beto"):
                nom = labels_limpios[k]
                rows_cmp.extend(
                    [
                        {"Modelo": nom, "Métrica": "Test Accuracy", "Valor (%)": m[k]["test_accuracy"] * 100},
                        {"Modelo": nom, "Métrica": "Test F1-Macro", "Valor (%)": m[k]["test_f1_macro"] * 100},
                        {"Modelo": nom, "Métrica": "CV 5-Fold F1", "Valor (%)": m[k]["cv_f1_mean"] * 100},
                        {"Modelo": nom, "Métrica": "Externo (28)", "Valor (%)": m[k]["externo_accuracy"] * 100},
                    ]
                )
            fig_cmp = px.bar(
                pd.DataFrame(rows_cmp),
                x="Métrica",
                y="Valor (%)",
                color="Modelo",
                barmode="group",
                color_discrete_sequence=[C_CYAN, C_INDIGO, C_EMERALD],
                title="Rendimiento Comparativo por Modelo (%)",
            )
            fig_cmp.update_layout(
                **make_plotly_layout(
                    theme,
                    height=370,
                    yaxis=dict(range=[0, 108], gridcolor=theme["grid"]),
                    legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"),
                )
            )
            st.plotly_chart(fig_cmp, width="stretch")

        with col_g2:
            df_rag = pd.DataFrame(
                [
                    {"Métrica": "Recall@1", "Sistema": "SBERT Solo", "Valor": rag_s["recall_at_1"]},
                    {"Métrica": "Recall@1", "Sistema": "SBERT + BETO", "Valor": rag_i["recall_at_1"]},
                    {"Métrica": "Recall@3", "Sistema": "SBERT Solo", "Valor": rag_s["recall_at_3"]},
                    {"Métrica": "Recall@3", "Sistema": "SBERT + BETO", "Valor": rag_i["recall_at_3"]},
                    {"Métrica": "MRR", "Sistema": "SBERT Solo", "Valor": rag_s["mrr"]},
                    {"Métrica": "MRR", "Sistema": "SBERT + BETO", "Valor": rag_i["mrr"]},
                ]
            )
            fig_rag = px.bar(
                df_rag,
                x="Métrica",
                y="Valor",
                color="Sistema",
                barmode="group",
                text="Valor",
                color_discrete_sequence=["#64748B", C_EMERALD],
                title="Recuperación RAG: SBERT Solo vs. Integrado (SBERT + BETO)",
            )
            fig_rag.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig_rag.update_layout(
                **make_plotly_layout(
                    theme,
                    height=370,
                    yaxis=dict(range=[0, 1.08], gridcolor=theme["grid"]),
                    legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"),
                )
            )
            st.plotly_chart(fig_rag, width="stretch")

        col_g3, col_g4 = st.columns(2)
        with col_g3:
            df_thr = pd.DataFrame(resultados["barrido_umbrales"])
            fig_thr = go.Figure()
            fig_thr.add_trace(
                go.Scatter(
                    x=df_thr["umbral"],
                    y=df_thr["aceptacion_en_dominio"] * 100,
                    mode="lines+markers",
                    name="Aceptación en dominio (%)",
                    line=dict(color=C_CYAN, width=2.6),
                )
            )
            fig_thr.add_trace(
                go.Scatter(
                    x=df_thr["umbral"],
                    y=df_thr["rechazo_fuera_dominio"] * 100,
                    mode="lines+markers",
                    name="Rechazo fuera de dominio (%)",
                    line=dict(color=C_ROSE, width=2.6),
                )
            )
            fig_thr.add_trace(
                go.Scatter(
                    x=df_thr["umbral"],
                    y=df_thr["exactitud_balanceada"] * 100,
                    mode="lines+markers",
                    name="Exactitud balanceada (%)",
                    line=dict(color=C_EMERALD, width=2.6, dash="dot"),
                )
            )
            fig_thr.add_vline(
                x=float(resultados.get("umbral_optimo", 0.30)),
                line_dash="dash",
                line_color=theme["text"],
                annotation_text=f"θ óptimo = {resultados.get('umbral_optimo', 0.30):.2f}",
            )
            fig_thr.update_layout(
                **make_plotly_layout(
                    theme,
                    height=370,
                    title="Calibración del Umbral Anti-Alucinación (θ)",
                    xaxis_title="Umbral de similitud (θ)",
                    yaxis_title="Porcentaje (%)",
                    yaxis=dict(range=[0, 108], gridcolor=theme["grid"]),
                    legend=dict(orientation="h", y=-0.24, x=0.5, xanchor="center"),
                )
            )
            st.plotly_chart(fig_thr, width="stretch")

        with col_g4:
            df_lat = pd.DataFrame(
                [
                    {"Pipeline": "TF-IDF + MLP (CPU)", "Latencia (ms)": lat["mlp_cpu_ms"], "Color": "Rápido"},
                    {"Pipeline": "CNN-BiLSTM (CUDA)", "Latencia (ms)": lat["cnn_cuda_ms"], "Color": "Rápido"},
                    {"Pipeline": "BETO (CUDA)", "Latencia (ms)": lat["beto_cuda_ms"], "Color": "GPU"},
                    {"Pipeline": "Chatbot completo (CUDA)", "Latencia (ms)": lat["chatbot_cuda_ms"], "Color": "GPU"},
                    {"Pipeline": "BETO (CPU)", "Latencia (ms)": lat["beto_cpu_ms"], "Color": "CPU"},
                ]
            ).sort_values("Latencia (ms)", ascending=True)
            fig_lat = px.bar(
                df_lat,
                x="Latencia (ms)",
                y="Pipeline",
                orientation="h",
                text="Latencia (ms)",
                color="Color",
                color_discrete_map={"Rápido": C_EMERALD, "GPU": C_CYAN, "CPU": C_AMBER},
                title="Latencia de Inferencia por Consulta (ms)",
            )
            fig_lat.update_traces(texttemplate="%{text:.2f} ms", textposition="outside")
            fig_lat.update_layout(
                **make_plotly_layout(
                    theme,
                    height=370,
                    showlegend=False,
                    xaxis=dict(range=[0, max(df_lat["Latencia (ms)"]) * 1.25], gridcolor=theme["grid"]),
                )
            )
            st.plotly_chart(fig_lat, width="stretch")

    # =========================================================================
    # VISTA 3: BASE DOCUMENTAL BUSCABLE (42 DOCUMENTOS)
    # =========================================================================
    else:
        docs = rec["documentos"]
        st.subheader(f"📚 Base Documental Verificada ({len(docs)} documentos)")
        f1, f2, f3 = st.columns([1.8, 1.0, 1.2])
        query_kb = f1.text_input(
            "🔍 Buscar por palabra clave:",
            placeholder="Ej.: bachiller, comedor, acta, Turnitin, admisión...",
            key="kb_search",
        )
        filtro_perfil = f2.selectbox(
            "Perfil",
            ["Todos", "Aspirante", "Estudiante", "Docente"],
            key="kb_profile",
        )
        cats_disp = ["Todas"] + sorted({d["categoria"] for d in docs})
        filtro_cat = f3.selectbox("Categoría", cats_disp, key="kb_category")

        filtrados = []
        q_norm = query_kb.strip().lower()
        for d in docs:
            if filtro_perfil != "Todos" and d["perfil"] != filtro_perfil:
                continue
            if filtro_cat != "Todas" and d["categoria"] != filtro_cat:
                continue
            if q_norm:
                blob = f"{d['doc_id']} {d['titulo']} {d['contenido']} {d['fuente_oficial']} {d['oficina_derivacion']}".lower()
                if q_norm not in blob:
                    continue
            filtrados.append(d)

        st.caption(f"Mostrando **{len(filtrados)}** de **{len(docs)}** documentos oficiales.")
        if not filtrados:
            st.info("No se encontraron documentos con los filtros actuales.")
            return

        df_kb = pd.DataFrame(filtrados)[
            ["doc_id", "perfil", "categoria", "titulo", "fuente_oficial", "oficina_derivacion"]
        ]
        st.dataframe(df_kb, width="stretch", hide_index=True)

        st.markdown("### Detalle de documentos")
        for d in filtrados:
            with st.expander(f"**{d['doc_id']}** — {d['titulo']} ({d['perfil']} · {d['categoria']})"):
                st.markdown(d["contenido"])
                st.caption(
                    f"📖 **Fuente:** {d['fuente_oficial']}  \n"
                    f"🏛️ **Oficina:** {d['oficina_derivacion']}"
                )


if __name__ == "__main__":
    main()
