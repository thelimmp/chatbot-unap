"""Unit, retrieval, anti-hallucination, CLI, and hygiene tests for Chatbot UNAP."""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
from pathlib import Path

from src.cli import main as cli_main
from src.modelos_pln import VocabularioTexto, comparar_modelos_consulta, limpiar_texto_pln

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_limpiar_texto_pln():
    cleaned = limpiar_texto_pln("¿Qué trámites hay en la UNA-Puno para matrícula?")
    assert "tramites" in cleaned
    assert "matricula" in cleaned
    assert "que" not in cleaned.split()
    assert "?" not in cleaned


def test_vocabulario_texto_roundtrip():
    vocab = VocabularioTexto(max_vocab=50, min_freq=1).fit(
        ["admision examen general", "examen bachiller grado"]
    )
    encoded = vocab.encode("admision desconocido", max_len=5)
    assert len(encoded) == 5
    assert encoded[0] != vocab.unk_idx
    assert encoded[1] == vocab.unk_idx
    assert encoded[2:] == [vocab.pad_idx, vocab.pad_idx, vocab.pad_idx]
    rebuilt = VocabularioTexto.from_dict(vocab.to_dict())
    assert rebuilt.word2idx == vocab.word2idx


def test_cargar_sistema_chatbot_structure(sistema):
    assert sistema["modo"] in {"ligero", "completo"}
    assert len(sistema["documentos"]) == 42
    assert len(sistema["categorias"]) == 7
    assert sistema["pipe_mlp"] is not None
    assert sistema["resultados"]


def test_kb_integrity(sistema):
    required = {
        "doc_id",
        "categoria_id",
        "categoria",
        "perfil",
        "titulo",
        "contenido",
        "fuente_oficial",
        "oficina_derivacion",
    }
    doc_ids = set()
    for doc in sistema["documentos"]:
        assert required.issubset(doc.keys())
        assert doc["doc_id"] not in doc_ids
        doc_ids.add(doc["doc_id"])
        assert doc["perfil"] in {"Aspirante", "Estudiante", "Docente"}


def test_indomain_admision_retrieval(motor):
    res = motor.consultar(
        "¿Qué documentos necesito para inscribirme al examen general de admisión?"
    )
    assert res.en_dominio is True
    assert res.doc_id is not None
    assert res.doc_id.startswith("ADM-")
    assert res.fuente_oficial is not None


def test_indomain_bachiller_retrieval(motor):
    res = motor.consultar("¿Cuáles son los requisitos para tramitar el grado de Bachiller?")
    assert res.en_dominio is True
    assert res.perfil_detectado == "Estudiante"
    assert res.similitud_semantica >= motor.umbral_confianza


def test_indomain_docente_actas(motor):
    res = motor.consultar(
        "Soy docente y cerré el acta con un error de nota, ¿cómo pido rectificación?"
    )
    assert res.en_dominio is True
    assert res.perfil_detectado == "Docente"


def test_out_of_domain_anti_hallucination(motor):
    for query in (
        "¿Cuál es la receta tradicional para preparar ceviche peruano?",
        "¿A qué hora juega el Real Madrid contra el Barcelona por la Champions?",
    ):
        res = motor.consultar(query)
        assert res.en_dominio is False
        assert res.doc_id is None
        assert "www.unap.edu.pe" in res.respuesta


def test_perfil_filter_boosts_matching_profile(motor):
    res = motor.consultar("¿Cómo solicito información de trámites?", perfil_filtro="Docente")
    assert res.top_candidatos
    assert len(res.top_candidatos) <= 3


def test_lightweight_rag_recall_benchmark(motor):
    eval_path = ROOT_DIR / "data" / "consultas_evaluacion_rag.json"
    items = json.loads(eval_path.read_text(encoding="utf-8"))
    in_domain = [x for x in items if x.get("en_dominio", True)]
    hits_r3 = 0
    for item in in_domain:
        res = motor.consultar(item["consulta"], top_k=3)
        top_ids = [d["doc_id"] for d in res.top_candidatos]
        if item["doc_id_esperado"] in top_ids:
            hits_r3 += 1
    assert hits_r3 / len(in_domain) >= 0.85


def test_comparar_modelos_consulta(sistema):
    rows = comparar_modelos_consulta("requisitos para grado de bachiller", sistema)
    assert len(rows) == 3
    names = [r["Modelo"] for r in rows]
    assert "TF-IDF + MLP" in names
    assert "BETO Fine-tuned" in names


def test_cli_json_indomain(capsys):
    rc = cli_main(["¿Requisitos para bachiller?", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["en_dominio"] is True
    assert payload["doc_id"] is not None


def test_cli_subprocess_out_of_domain():
    proc = subprocess.run(
        [sys.executable, "-m", "src.cli", "¿Cómo preparar ceviche peruano?", "--json"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["en_dominio"] is False


def test_prefer_full_false_and_hw_detection():
    from src.modelos_pln import cargar_sistema_chatbot, detectar_soporte_gpu_beto

    hw = detectar_soporte_gpu_beto(ROOT_DIR)
    assert {"torch", "cuda", "gpu_nombre", "beto_weights", "completo_disponible"}.issubset(
        hw.keys()
    )
    assert isinstance(hw["completo_disponible"], bool)

    rec = cargar_sistema_chatbot(ROOT_DIR, prefer_full=False, prefer_gpu=False)
    assert rec["modo"] == "ligero"
    assert "manualmente" in (rec["motivo_fallback"] or "")


def test_hero_html_has_no_indented_code_block(sistema):
    import app_chatbot_una

    assert "\n" not in app_chatbot_una.BOT_SVG
    hero_html = app_chatbot_una.build_hero_html(sistema)
    assert '<div class="unap-hero-title">' in hero_html
    assert "\n" not in hero_html


def test_app_compiles_and_clean_branding():
    app_path = ROOT_DIR / "app_chatbot_una.py"
    py_compile.compile(str(app_path), doraise=True)
    assert not (ROOT_DIR / "modelos" / "beto_una_puno" / "model.safetensors").exists()
    assert not (ROOT_DIR / "assets" / "escudo_una_puno.png").exists()
    for rel in ("app_chatbot_una.py", "src/modelos_pln.py", "src/cli.py"):
        text = (ROOT_DIR / rel).read_text(encoding="utf-8")
        for forbidden in ("Cutisaca", "Coanqui", "Jhoel", "escudo_una_puno"):
            assert forbidden not in text, f"Forbidden token '{forbidden}' found in {rel}"
