#!/bin/bash
# Activa el entorno virtual y lanza el sistema LSP.
# Uso: ./run.sh  o  bash run.sh
cd "$(dirname "$0")"
source venv/bin/activate
python main.py "$@"
