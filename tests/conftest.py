"""Shared pytest fixtures for Chatbot UNAP."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.modelos_pln import cargar_sistema_chatbot  # noqa: E402


@pytest.fixture(scope="session")
def sistema():
    return cargar_sistema_chatbot(ROOT_DIR)


@pytest.fixture(scope="session")
def motor(sistema):
    return sistema["motor"]
