#!/usr/bin/env bash
# Caption and score Karpathy val with a trained run's checkpoints/<run>/best.pt: greedy decoding, then beam search
# with beam sizes 3 and 5 and length penalties 0, 0.5 and 1 (Step 3). Choose the decoding here; score test once after.
#   scripts/sweep_val.sh run_b
# Detached:
#   setsid nohup scripts/sweep_val.sh run_b > outputs/run_b/sweep_val.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
RUN="${1:?usage: scripts/sweep_val.sh <run>}"
PY=.venv/bin/python
scripts/disk_guard.sh & guard=$!
trap 'kill $guard 2>/dev/null' EXIT
$PY -m src.generate --run "$RUN" --split val
for k in 3 5; do
    for lp in 0 0.5 1; do
        if [[ "$lp" == 0 ]]; then
            $PY -m src.generate --run "$RUN" --split val --beam-size "$k"
        else
            $PY -m src.generate --run "$RUN" --split val --beam-size "$k" --length-penalty "$lp"
        fi
    done
done
grep -H '"CIDEr"' "outputs/$RUN"/metrics_val_*.json
echo "val sweep for $RUN finished"
