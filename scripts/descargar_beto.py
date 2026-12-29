"""Descarga opcional de los pesos BETO fine-tuned (429 MB) desde GitHub Releases.

Uso:
    python scripts/descargar_beto.py
    python scripts/descargar_beto.py --force
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

DEFAULT_URL = (
    "https://github.com/thelimmp/chatbot-unap/releases/download/"
    "v1.0.0/beto_una_puno_model.safetensors"
)
BASE_DIR = Path(__file__).resolve().parent.parent
DEST_PATH = BASE_DIR / "modelos" / "beto_una_puno" / "model.safetensors"


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    if total_size <= 0:
        return
    downloaded = min(block_num * block_size, total_size)
    pct = downloaded / total_size * 100.0
    mb_done = downloaded / (1024 * 1024)
    mb_total = total_size / (1024 * 1024)
    print(f"\rDescargando BETO: {pct:5.1f}% ({mb_done:.1f} / {mb_total:.1f} MB)", end="", flush=True)


def descargar_pesos(url: str = DEFAULT_URL, dest: Path = DEST_PATH, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"El archivo ya existe en {dest} ({size_mb:.1f} MB). Usa --force para volver a descargar.")
        return dest

    tmp_path = dest.with_suffix(".safetensors.part")
    print(f"Descargando pesos BETO desde:\n  {url}\nDestino:\n  {dest}")
    try:
        urllib.request.urlretrieve(url, tmp_path, reporthook=_progress_hook)
        print()
        tmp_path.replace(dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"Descarga completada: {dest} ({size_mb:.1f} MB)")
    print("Para activar el modo completo (BETO + Sentence-BERT), instala: pip install -r requirements-gpu.txt")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Descarga los pesos BETO fine-tuned para Chatbot UNAP.")
    parser.add_argument("--url", default=DEFAULT_URL, help="URL directa al archivo model.safetensors.")
    parser.add_argument("--dest", type=Path, default=DEST_PATH, help="Ruta de destino local.")
    parser.add_argument("--force", action="store_true", help="Sobrescribir el archivo si ya existe.")
    args = parser.parse_args(argv)

    try:
        descargar_pesos(url=args.url, dest=args.dest, force=args.force)
        return 0
    except Exception as exc:
        print(f"\nError descargando los pesos BETO: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
