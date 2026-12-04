#!/bin/bash
# export_model.sh — экспорт модели Т-3 ОДНОЙ командой: чекпоинт -> ternary_export.npz -> GGUF.
# Использование:
#   ./export_model.sh              # passes=3 (боевой луп) -> checkpoints/t3_v2/t3-native.gguf
#   ./export_model.sh 1            # passes=1 (однопроходный) -> t3-native.gguf
#   ./export_model.sh 3 путь.gguf  # свои passes и выход
# CPU-форсированно, чтобы не трогать тренер (быстро: ~35с).
cd "$(dirname "$0")"
PY=/Users/roman/Резонанс/.venv312/bin/python
PASSES="${1:-3}"
OUT="${2:-checkpoints/t3_v2/t3-native.gguf}"

echo "[1/2] чекпоинт -> ternary_export.npz"
$PY -c "import mlx.core as mx; mx.set_default_device(mx.cpu); import runpy; runpy.run_path('export_ternary.py', run_name='__main__')" || { echo "ОШИБКА на шаге 1"; exit 1; }

echo "[2/2] ternary_export.npz -> $OUT (passes=$PASSES)"
$PY -c "import mlx.core as mx; mx.set_default_device(mx.cpu); import runpy, sys; sys.argv=['export_gguf.py', '$OUT', '$PASSES']; runpy.run_path('export_gguf.py', run_name='__main__')" || { echo "ОШИБКА на шаге 2"; exit 1; }

echo "ГОТОВО: $OUT (passes=$PASSES)"
