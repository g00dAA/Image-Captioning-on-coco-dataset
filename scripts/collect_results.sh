#!/usr/bin/env bash
# Copy each run's small text records from outputs/<run>/ (git-ignored) into results/runs/<run>/ (tracked): the run
# config, the training log and summary, every metrics file and the bootstrap reports. Captions, per-image scores,
# vocabularies, code snapshots and checkpoints stay out: they are large and can be regenerated from the runs.
#   scripts/collect_results.sh run_a run_b run_c1 run_c2 run_c3 run_c4
set -euo pipefail
cd "$(dirname "$0")/.."
(( $# )) || { echo "usage: scripts/collect_results.sh <run>..." >&2; exit 1; }
for run in "$@"; do
    src="outputs/$run" dst="results/runs/$run"
    [[ -d "$src" ]] || { echo "no $src" >&2; exit 1; }
    mkdir -p "$dst"
    for f in "$src"/{config.json,train_summary.json,log.csv,metrics_*.json,bootstrap_*.txt}; do
        [[ -e "$f" ]] && cp "$f" "$dst/"
    done
    echo "$run: $(ls "$dst" | wc -l) files"
done
