# Image Captioning on COCO

A model that writes a one-sentence caption for a photo, trained on MS COCO. This repository has two parts:

- **2024: the original notebook** (`image_captioning_on_coco_dataset.ipynb`, TensorFlow/Keras). It trains a frozen
  InceptionV3 image encoder with a 1-layer Transformer encoder and a 1-layer Transformer decoder on 70,000 COCO 2017
  captions. The notebook is kept unchanged as the record of the 2024 work; its outputs are stripped. Screenshots of
  its one executed run (training logs, loss plot, two sample captions) were in `image captioning results.pdf`, which
  is no longer in the current files but is still in the git history (commit `d888f44`).
- **2026: the follow-up** (`src/`, PyTorch). It ports the 2024 model, measures it with the standard caption metrics
  (BLEU, METEOR, ROUGE-L, CIDEr) on the standard Karpathy test split, and then improves it one step at a time, with
  a confidence interval for every gain.

## Results

Karpathy test split: 5,000 images, 5 reference captions each, scored with `pycocoevalcap`. Each run changes one
thing from the run before it. The checkpoint and the decoding were chosen on the val split, and each final run was
scored on test once. The 95% intervals come from a paired bootstrap over the test images (10,000 resamples).

| Run | What changed | Decoding | BLEU-4 | METEOR | CIDEr [95% CI] |
|---|---|---|---|---|---|
| A | The 2024 model and recipe, measured properly (the baseline) | greedy | 0.2214 | 0.2095 | 0.7030 [0.6866, 0.7199] |
| B | Data pipeline fixed: all of Karpathy train, no augmentation, train-only vocabulary; beam search | beam 5 | 0.2900 | 0.2412 | 0.9027 [0.8831, 0.9218] |
| C | Training recipe: AdamW with warmup and cosine decay, checkpoint on val CIDEr, label smoothing | beam 3 | 0.3096 | 0.2511 | 0.9722 [0.9520, 0.9925] |
| **D** | **Frozen CLIP ViT-B/32 image features instead of InceptionV3** | **beam 5** | **0.3618** | **0.2769** | **1.1561 [1.1345, 1.1775]** |

- **Run D vs Run A: CIDEr +0.4531 [+0.4342, +0.4729]** with the same 10M-parameter 2024 model. Every step's gain
  has a 95% interval above zero: B − A +0.1997, C − B +0.0696, D − C +0.1839.
- Beam search used a length penalty of 0.5 in every final run.
- Every metric, the val results, the Step 4 variants that were tried and dropped (including a larger Transformer
  that did worse), caption variety and all the paired comparisons are in [`results/results.md`](results/results.md).
  The run records (config, training log, metrics) are in `results/runs/`.
- Published results from papers, for context only and not as a ranking, are also in
  [`results/results.md`](results/results.md#published-results-for-context-only).

Test images with two of their reference captions and the captions from Run A and Run D. The images are picked at
random from the top, middle and bottom tenth by Run D's CIDEr, so the bottom row shows failures:

![Example captions](results/qualitative.png)

### A note on the 2024 numbers

The 2024 notebook reported only **masked next-token accuracy under teacher forcing** (best val 0.4365) and loss
(best val 3.0505), on its own random 80/20 split of 70,000 captions (from the screenshots of its run). These numbers show how often the model guesses
the next word of a human caption. They do not measure the captions the model writes, and they cannot be compared
with caption metrics or with papers. The notebook also sampled its captions from COCO train2017, which contains
most of COCO val2014, where the Karpathy val and test images come from; and the 2024 weights were not saved. So
Run A trains the same model and recipe again on Karpathy train only and gives the 2024 approach a proper score: test
CIDEr 0.7030.

## Setup

Linux (or WSL) with an NVIDIA GPU; the results were produced on a GTX 1660 Ti with 6 GB. Python 3.12 and Java,
which `pycocoevalcap` needs for its tokenizer and METEOR.

```bash
git clone https://github.com/g00dAA/Image-Captioning-on-coco-dataset
cd Image-Captioning-on-coco-dataset
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements.txt
sudo apt install default-jre-headless
```

Data: COCO 2014 images and the Karpathy split (`dataset_coco.json`). The download is about 19 GB, and the same
again once unpacked. The script keeps the zip files; running it again after deleting them downloads them again.

```bash
scripts/download_data.sh ~/data/coco
ln -s ~/data/coco data        # or: export COCO_DIR=~/data/coco
```

Run outputs (captions, metrics, logs) go to `outputs/<run>/` and model weights to `checkpoints/<run>/`. Both are
git-ignored and can be symlinks to a bigger disk. CLIP ViT-B/32 (605 MB) downloads from Hugging Face on first use.
Trained weights are not included in the repository.

## Running it

```bash
python -m pytest -q             # unit tests, about 2 minutes; tests that need the images, CLIP or Java skip without them
scripts/run_a.sh                # Run A: train the 2024 recipe, caption and score val and test
scripts/run_b.sh                # Run B: train, then the val decoding sweep (test commands are in the script header)
scripts/run_c1_c2.sh            # Step 4, C1 and C2 (val only)
scripts/run_c3_c4.sh            # Step 4, C3 and C4 (val only); C3 became Run C:
python -m src.generate --run run_c3 --split test --beam-size 3 --length-penalty 0.5
scripts/run_d.sh                # Run D: train, val sweep, test once, bootstraps against Runs C and A
```

The scripts run in this order because each one compares against the runs before it. Training time on the GTX 1660
Ti: Run A 2.0 hours; each 12-epoch run of Steps 2–5 3.0–3.6 hours, plus about 20 minutes for the val sweep; the
larger Transformer (C4) 5.9 hours. Long runs can be detached
(`setsid nohup scripts/run_d.sh > outputs/run_d.log 2>&1 < /dev/null &`). `src.train` saves its full state after
every epoch, so an interrupted run continues when the same command is rerun with `--resume`; the Step 4 and Step 5
scripts do this themselves.

The steps one at a time, for a new run `my_run`:

```bash
python -m src.train --run my_run --backbone clip_vit_b32 --optimizer adamw --weight-decay 0.01 --warmup-steps 2000 \
    --schedule cosine --epochs 12 --patience 12 --select-on cider --label-smoothing 0.1
scripts/sweep_val.sh my_run      # greedy, and beam 3/5 with length penalty 0/0.5/1, on val
python -m src.generate --run my_run --split test --beam-size 5 --length-penalty 0.5   # test: once, at the end
python -m src.evaluate outputs/my_run/captions_test_beam5_lp0.5.json --split test    # score a captions file
python -m src.bootstrap outputs/run_a/per_image_test_greedy.json outputs/my_run/per_image_test_beam5_lp0.5.json
python -m src.qualitative --runs run_a my_run --decoding greedy beam5_lp0.5 --out my_figure.png
scripts/collect_results.sh my_run   # copy the small run records into results/runs/
```

Each module explains its options with `--help`.

## What is in the repository

| Path | Contents |
|---|---|
| `image_captioning_on_coco_dataset.ipynb` | The 2024 notebook, unchanged |
| `src/data.py` | Karpathy split, caption cleaning, vocabulary |
| `src/models/keras2024.py` | The 2024 model, ported to PyTorch with the Keras layer sizes and defaults |
| `src/models/transformer.py` | A standard pre-norm Transformer (tried in Step 4 as C4, dropped) |
| `src/train_2024.py`, `src/train.py` | Run A's recipe; Runs B–D (all Step 4 options are flags) |
| `src/images.py`, `src/backbones.py` | Frozen InceptionV3 and CLIP ViT-B/32 features, computed on the fly from the JPEGs |
| `src/decode.py` | Greedy decoding and batched beam search with a length penalty |
| `src/generate.py`, `src/evaluate.py` | Caption a split with a checkpoint; score captions with `pycocoevalcap` |
| `src/bootstrap.py`, `src/qualitative.py` | Paired bootstrap CIs; the example-captions figure |
| `src/extract_features.py`, `src/features.py` | An optional on-disk feature cache (not used for the results: no disk space) |
| `src/scst.py`, `src/cider_reward.py` | Self-critical sequence training with a CIDEr-D reward: **written and unit-tested, never run** |
| `scripts/` | One script per run, the val sweep, the data download, collecting results |
| `tests/` | Unit tests (pytest) |
| `results/` | Results write-up, run records and the figure |
| `LICENSE` | MIT license |

## Limitations

- One training seed per run. The intervals cover the choice of test images, not training randomness.
- SCST (reinforcement-learning fine-tuning on CIDEr) is implemented and tested on toy models, but it was never run.
  No result here comes from it.
- The image backbones stay frozen. Run D's val CIDEr was still rising at its last epoch, so longer training is
  untested.

## Credits

- The 2024 model code closely follows the official Keras example
  [Image Captioning](https://keras.io/examples/vision/image_captioning/) by A_K_Nain (from
  [keras-team/keras-io](https://github.com/keras-team/keras-io), Apache License 2.0).
- MS COCO: Lin et al., 2014, *Microsoft COCO: Common Objects in Context*. The Karpathy split: Karpathy and Fei-Fei,
  2015, *Deep Visual-Semantic Alignments for Generating Image Descriptions*.
- Metrics: [`pycocoevalcap`](https://github.com/salaniz/pycocoevalcap), the COCO caption evaluation toolkit (Chen et
  al., 2015, *Microsoft COCO Captions: Data Collection and Evaluation Server*); CIDEr-D: Vedantam et al., 2015.
- CLIP: Radford et al., 2021, *Learning Transferable Visual Models From Natural Language Supervision*; the
  `openai/clip-vit-base-patch32` weights through Hugging Face Transformers. InceptionV3: Szegedy et al., 2016, with
  torchvision's ImageNet weights.
- SCST: Rennie et al., 2017, *Self-critical Sequence Training for Image Captioning*; the mean-of-other-samples
  baseline: Luo, 2020, *A Better Variant of Self-Critical Sequence Training*.

## License

MIT; see [`LICENSE`](LICENSE). The COCO images and captions, the CLIP and InceptionV3 weights and the Keras example
keep their own licenses and terms.
