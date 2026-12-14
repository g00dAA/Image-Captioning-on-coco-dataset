#!/usr/bin/env bash
# Step 4, C3 then C4 in one go (Ahmed, 2026-12-14), each followed by the val decoding sweep. Both start from C2's
# recipe (AdamW, weight decay 0.01, 2,000 warmup steps, cosine to 0 over 12 epochs, peak lr 1e-3, no early stopping,
# checkpoint chosen on greedy val CIDEr) and change one thing:
#   run_c3: label smoothing 0.1, on the 2024 model as in C2.
#   run_c4: the pre-norm Transformer (src/models/transformer.py: d_model 512, 8 heads, 1 encoder and 3 decoder layers,
#           GELU feed-forward 2048, dropout 0.1, tied embeddings). Label smoothing 0.1 only if C3's best val CIDEr over
#           the decoding sweep beats C2's (0.9364, beam 3 lp 0.5): beam search is what the results report, and C1
#           showed greedy and beam can disagree. Rule fixed before C3 ran.
# Val only: test is scored once, for the final Run C. Safe to rerun after an interruption: a run with a last.pt is
# resumed, a finished run is skipped, and the sweep skips decodings already scored.
#   setsid nohup scripts/run_c3_c4.sh > outputs/run_c3_c4.log 2>&1 < /dev/null &
# Smoke test (small feature cache, no sweep; the rule then falls back to greedy val CIDEr):
#   PREFIX=smoke_ SKIP_SWEEP=1 EXTRA="--feature-cache inception_v3_first200 --limit-images 200 ..." scripts/run_c3_c4.sh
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

C2_RECIPE="--backbone inception_v3 --optimizer adamw --weight-decay 0.01 --warmup-steps 2000 --schedule cosine
           --epochs 12 --patience 12 --select-on cider"

train "${PREFIX}c3" $C2_RECIPE --label-smoothing 0.1
smoothing=$($PY - "${PREFIX}c3" <<'PYEOF'
import glob, json, sys

def best(run):   # best val CIDEr over the sweep's decodings; greedy val CIDEr from training if the sweep was skipped
    scores = {f.split("metrics_val_")[1][:-5]: json.load(open(f))["CIDEr"]
              for f in glob.glob(f"outputs/{run}/metrics_val_*.json")}
    if scores:
        name = max(scores, key=scores.get)
        return scores[name], name
    return json.load(open(f"outputs/{run}/train_summary.json"))["best"]["val_cider"], "greedy, during training"

c3, c3_how = best(sys.argv[1])
c2, c2_how = best("run_c2")
keep = c3 is not None and c3 > c2
print(f"C3 best val CIDEr {c3} ({c3_how}) vs C2 {c2} ({c2_how}): {'keep' if keep else 'drop'} label smoothing for C4",
      file=sys.stderr)
print("--label-smoothing 0.1" if keep else "--label-smoothing 0")
PYEOF
)
train "${PREFIX}c4" $C2_RECIPE --model transformer $smoothing
echo "C3 and C4 finished"
