#!/usr/bin/env bash
# Step 5, Run D: Run C's model and recipe (run_c3: the 2024 model, AdamW with weight decay 0.01, 2,000 warmup steps,
# cosine to 0 over 12 epochs, peak lr 1e-3, label smoothing 0.1, checkpoint on greedy val CIDEr) with one change: frozen
# CLIP ViT-B/32 features (50 x 768) instead of InceptionV3 (64 x 2048), computed on the fly.
# Then the val decoding sweep; the decoding with the best val CIDEr (rule fixed before the run) is scored on test once,
# with greedy decoding, and compared with Run C by paired bootstrap on val and test (outputs/<run>/bootstrap.txt).
# Safe to rerun after an interruption: training resumes from last.pt, and decodings already scored are skipped.
#   setsid nohup scripts/run_d.sh > outputs/run_d.log 2>&1 < /dev/null &
# Smoke test: RUN=smoke_d SKIP_SWEEP=1 EXTRA="--limit-images 200 --epochs 2" scripts/run_d.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
RUN=${RUN:-run_d}
EXTRA=${EXTRA:-}
SKIP_SWEEP=${SKIP_SWEEP:-}
C=run_c3   # Run C
scripts/disk_guard.sh & guard=$!
trap 'kill $guard 2>/dev/null' EXIT

ARGS="--backbone clip_vit_b32 --optimizer adamw --weight-decay 0.01 --warmup-steps 2000 --schedule cosine
      --epochs 12 --patience 12 --select-on cider --label-smoothing 0.1"
if [[ -f "checkpoints/$RUN/last.pt" ]]; then
    $PY -m src.train --run "$RUN" $ARGS $EXTRA --resume
elif [[ -f "outputs/$RUN/train_summary.json" ]]; then
    echo "$RUN already trained"
else
    $PY -m src.train --run "$RUN" $ARGS $EXTRA --overwrite
fi
[[ -n "$SKIP_SWEEP" ]] && { echo "$RUN trained (sweep and test skipped)"; exit 0; }
scripts/sweep_val.sh "$RUN"

best() {   # best <run>: the decoding with the highest val CIDEr in the sweep
    $PY - "$1" <<'PYEOF'
import glob, json, sys
scores = {f.split("metrics_val_")[1][:-5]: json.load(open(f))["CIDEr"] for f in glob.glob(f"outputs/{sys.argv[1]}/metrics_val_*.json")}
print(max(scores, key=scores.get))
PYEOF
}
decoding_args() {   # greedy -> nothing; beam3 -> --beam-size 3; beam3_lp0.5 -> --beam-size 3 --length-penalty 0.5
    [[ $1 =~ ^beam([0-9]+)(_lp(.+))?$ ]] && echo "--beam-size ${BASH_REMATCH[1]}${BASH_REMATCH[3]:+ --length-penalty ${BASH_REMATCH[3]}}"
    return 0
}
d_best=$(best "$RUN"); c_best=$(best "$C")
echo "decoding chosen on val: $d_best (Run C: $c_best)"
for dec in greedy "$d_best"; do
    if [[ -f "outputs/$RUN/metrics_test_$dec.json" ]]; then
        echo "test $dec already scored"
    else
        $PY -m src.generate --run "$RUN" --split test $(decoding_args "$dec")
    fi
done
{
    for split in val test; do
        for pair in "greedy greedy" "$c_best $d_best"; do
            set -- $pair
            echo "== $split: $C $1 -> $RUN $2"
            $PY -m src.bootstrap "outputs/$C/per_image_${split}_$1.json" "outputs/$RUN/per_image_${split}_$2.json"
        done
    done
    echo "== test: run_a greedy -> $RUN $d_best"
    $PY -m src.bootstrap outputs/run_a/per_image_test_greedy.json "outputs/$RUN/per_image_test_$d_best.json"
} > "outputs/$RUN/bootstrap.txt" 2>&1
grep -E '^==|B - A' "outputs/$RUN/bootstrap.txt"
echo "Run D finished"
