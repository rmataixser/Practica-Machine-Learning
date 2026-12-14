"""Permite lanzar la demo con:   python -m src.demo_terminal
o ejecutando este archivo directamente (por ejemplo, con el botón de VS Code)."""

import sys
from pathlib import Path

# Añadimos la raíz del repositorio para que Python encuentre la carpeta src
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from src.demo_terminal.app import main

main()