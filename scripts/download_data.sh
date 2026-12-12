#!/usr/bin/env bash
# Download COCO 2014 images, the 2014 caption annotations and the Karpathy split.
# Usage: scripts/download_data.sh [DATA_DIR]   (default: ~/data/coco, about 19 GB zipped + 19 GB unpacked)
# Safe to re-run: wget -c resumes partial downloads, and finished extractions are skipped.
set -euo pipefail

DATA_DIR="${1:-$HOME/data/coco}"
ZIPS="$DATA_DIR/zips"
mkdir -p "$ZIPS"

fetch() {  # fetch URL: resumable download into $ZIPS
    wget -c --progress=dot:giga -P "$ZIPS" "$1"
}

unpack() {  # unpack ZIP into $DATA_DIR once; a .done file marks a finished extraction
    local zip="$1" done_file="$DATA_DIR/.$1.done"
    if [[ -e "$done_file" ]]; then
        echo "skip $zip: already unpacked"
    else
        echo "unpacking $zip"
        python3 -I -m zipfile -e "$ZIPS/$zip" "$DATA_DIR"
        touch "$done_file"
    fi
}

fetch https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip
fetch http://images.cocodataset.org/annotations/annotations_trainval2014.zip
# The two image archives download in parallel.
fetch http://images.cocodataset.org/zips/val2014.zip & val_pid=$!
fetch http://images.cocodataset.org/zips/train2014.zip & train_pid=$!
wait "$val_pid"; wait "$train_pid"  # each wait fails (and set -e stops) if that download failed

# caption_datasets.zip also holds the Flickr8k/30k splits; keep only the COCO one.
if [[ ! -e "$DATA_DIR/dataset_coco.json" ]]; then
    python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extract("dataset_coco.json", sys.argv[2])' \
        "$ZIPS/caption_datasets.zip" "$DATA_DIR"
fi
unpack annotations_trainval2014.zip
unpack val2014.zip
unpack train2014.zip

echo "train2014: $(find "$DATA_DIR/train2014" -name '*.jpg' | wc -l) images (expected 82783)"
echo "val2014:   $(find "$DATA_DIR/val2014" -name '*.jpg' | wc -l) images (expected 40504)"
echo "done"
