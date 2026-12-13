#!/usr/bin/env bash
# Step 4, C1 then C2 in one go (Ahmed, 2026-12-12), each followed by the val decoding sweep:
#   run_c1: Run B's recipe, but keep the checkpoint and early-stop on greedy val CIDEr (--select-on cider).
#   run_c2: AdamW (weight decay 0.01) with 2,000 warmup steps, then cosine decay to 0 over 12 epochs, same peak
#           learning rate (1e-3). No early stopping (patience 12), so the schedule runs to its end; the best epoch is
#           still kept. Selection: C1's rule if C1's best val CIDEr beats Run B's (0.8176 at its chosen epoch), else
#           Run B's (val loss; --log-val-cider still logs CIDEr). Rule fixed before C1 ran.
# Val only: test is scored once, for the final Run C. Safe to rerun after an interruption: a run with a last.pt is
# resumed, a finished run is skipped, and the sweep skips decodings already scored.
#   setsid nohup scripts/run_c1_c2.sh > outputs/run_c1_c2.log 2>&1 < /dev/null &
# Smoke test (small feature cache, no sweep):
#   PREFIX=smoke_ SKIP_SWEEP=1 EXTRA="--feature-cache inception_v3_first200 --limit-images 200 ..." scripts/run_c1_c2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
PREFIX=${PREFIX:-run_}
EXTRA=${EXTRA:-}
SKIP_SWEEP=${SKIP_SWEEP:-}
scripts/disk_guard.sh & guard=$!
trap 'kill $guard 2>/dev/null' EXIT

train() {   # train <run> <src.train arguments...>: start it, resume it, or skip it if it finished; then the val sweep
    local run=$1; shift
    if [[ -f "checkpoints/$run/last.pt" ]]; then
        $PY -m src.train --run "$run" "$@" $EXTRA --resume
    elif [[ -f "outputs/$run/train_summary.json" ]]; then
        echo "$run already trained"
    else   # never started, or stopped before its first epoch ended (nothing worth keeping)
        $PY -m src.train --run "$run" "$@" $EXTRA --overwrite
    fi
    [[ -n "$SKIP_SWEEP" ]] || scripts/sweep_val.sh "$run"
}

train "${PREFIX}c1" --backbone inception_v3 --select-on cider
selection=$($PY - "${PREFIX}c1" <<'PYEOF'
import json, sys
c1 = json.load(open(f"outputs/{sys.argv[1]}/train_summary.json"))["best"]["val_cider"]
b = json.load(open("outputs/run_b/train_summary.json"))["best"]["val_cider"]
keep = c1 is not None and c1 > b
print(f"C1 best val CIDEr {c1} vs Run B {b}: {'keep' if keep else 'drop'} C1's selection rule for C2", file=sys.stderr)
print("--select-on cider" if keep else "--log-val-cider")
PYEOF
)
train "${PREFIX}c2" --backbone inception_v3 --optimizer adamw --weight-decay 0.01 --warmup-steps 2000 \
    --schedule cosine --epochs 12 --patience 12 $selection
echo "C1 and C2 finished"
