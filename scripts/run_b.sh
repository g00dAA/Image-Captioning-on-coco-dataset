#!/usr/bin/env bash
# Run B end to end: train on the full Karpathy train split with the 2024 model and optimizer, InceptionV3 features
# computed on the fly (src/train.py), then caption and score val with greedy decoding and with beam search
# (Step 3, scripts/sweep_val.sh).
# Test is scored only after the decoding is chosen on val:
#   .venv/bin/python -m src.generate --run run_b --split test                       # greedy
#   .venv/bin/python -m src.generate --run run_b --split test --beam-size K [--length-penalty a]
# Detached:
#   mkdir -p outputs/run_b && setsid nohup scripts/run_b.sh run_b > outputs/run_b/run.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
RUN="${1:-run_b}"
PY=.venv/bin/python
scripts/disk_guard.sh & guard=$!
trap 'kill $guard 2>/dev/null' EXIT
$PY -m src.train --run "$RUN" --backbone inception_v3 --log-val-cider
scripts/sweep_val.sh "$RUN"
echo "run $RUN finished"
