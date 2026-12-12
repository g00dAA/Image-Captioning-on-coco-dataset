#!/usr/bin/env bash
# Run A end to end: train the 2024 model and recipe (src/train_2024.py), then caption Karpathy val and test with
# greedy decoding and score them (src/generate.py). Nothing is chosen on val in Run A, so test is scored right away.
# Detached, so that it survives the terminal:
#   mkdir -p outputs/run_a && setsid nohup scripts/run_a.sh run_a > outputs/run_a/run.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
RUN="${1:-run_a}"
PY=.venv/bin/python
$PY -m src.train_2024 --run "$RUN"
$PY -m src.generate --run "$RUN" --split val
$PY -m src.generate --run "$RUN" --split test
echo "run $RUN finished"
