"""Command-line interface for querying Chatbot UNAP.

Usage:
    python -m src.cli "¿Requisitos para bachiller?"
    python -m src.cli "¿Cómo me inscribo al examen general?" --perfil Aspirante --json
    python -m src.cli "¿Cómo preparar ceviche peruano?" --umbral 0.30 --json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import List, Optional

from .modelos_pln import cargar_sistema_chatbot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Consulta el motor semántico de Chatbot UNAP (Modo Completo BETO/SBERT o Modo Ligero TF-IDF+MLP).",
    )
    parser.add_argument(
        "consulta",
        nargs="+",
        help="Pregunta a evaluar.",
    )
    parser.add_argument(
        "--perfil",
        choices=["Todos", "Aspirante", "Estudiante", "Docente"],
        default="Todos",
        help="Filtro opcional de perfil institucional (default: Todos).",
    )
    parser.add_argument(
        "--umbral",
        type=float,
        default=None,
        help="Umbral anti-alucinación theta (default: valor de config_sistema.json).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Peso de similitud semántica alpha (default: valor de config_sistema.json).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Cantidad de documentos candidatos a incluir (default: 3).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Imprime la respuesta en formato JSON.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = build_parser()
    args = parser.parse_args(argv)
    consulta = " ".join(args.consulta).strip()
    if not consulta:
        print("Error: proporciona una consulta no vacía.", file=sys.stderr)
        return 2

    rec = cargar_sistema_chatbot()
    motor = rec["motor"]

    if args.umbral is not None:
        motor.umbral_confianza = float(args.umbral)
    if args.alpha is not None:
        alpha = max(0.0, min(1.0, float(args.alpha)))
        motor.alpha_semantica = alpha
        motor.beta_intencion = round(1.0 - alpha, 2)

    res = motor.consultar(consulta, perfil_filtro=args.perfil, top_k=args.top_k)

    if args.as_json:
        payload = asdict(res)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    estado = "RESPUESTA VERIFICADA" if res.en_dominio else "CONTROL ANTI-ALUCINACIÓN ACTIVADO"
    print(f"[{estado} | Modo: {res.modo_motor.upper()} | Latencia: {res.latencia_ms:.1f} ms]")
    if res.en_dominio:
        print(f"Documento: {res.doc_id} — {res.titulo_documento}")
        print(f"Perfil: {res.perfil_detectado} | Categoría: {res.categoria}")
    print(f"Similitud: {res.similitud_semantica:.3f} | Confianza intención: {res.confianza_intencion*100:.1f} %")
    print(f"\n{res.respuesta}\n")
    if res.fuente_oficial:
        print(f"Fuente: {res.fuente_oficial}")
    print(f"Derivación: {res.oficina_derivacion}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
