# Results (final, 2026-12-15)

Steps 1–5 of the improvement plan are done, and Run D (`run_d`) is the final run. Every number below was produced by
the code in this repository, except the published results in the section marked as such. The run records are in
`results/runs/<run>/` (config, training log, summary, metrics, bootstrap reports), copied from `outputs/` by
`scripts/collect_results.sh`. Example captions: `qualitative.png`.

- **Data:** COCO 2014 images, Karpathy split (train 113,287 / val 5,000 / test 5,000 images, 5 reference captions each).
- **Metrics:** BLEU-1–4, METEOR, ROUGE-L and CIDEr-D from `pycocoevalcap` (PTB tokenizer). Papers often report them ×100.
- **Rules:** settings (epoch, decoding) are chosen on val; test is scored once per final run. 95% confidence intervals
  come from a paired bootstrap over images on per-image CIDEr (10,000 resamples, `src/bootstrap.py`).

## Summary: what each step changed (Karpathy test)

Each run changes one thing from the run before it. Test CIDEr uses the decoding chosen on val for each run; the gain
is the paired bootstrap difference against the previous step, with its 95% CI.

| Step | Run | What changed | Decoding (chosen on val) | Test CIDEr [95% CI] | Gain [95% CI] |
|---|---|---|---|---|---|
| 1 | Run A (`run_a`) | The 2024 model and recipe, measured with caption metrics (the baseline) | greedy | 0.7030 [0.6866, 0.7199] | — |
| 2–3 | Run B (`run_b`) | Data pipeline fixed (full Karpathy train, no augmentation, train-only vocabulary), plus beam search | beam 5, lp 0.5 | 0.9027 [0.8831, 0.9218] | +0.1997 [+0.1828, +0.2163] vs A |
| 4 | Run C (`run_c3`) | Training recipe: checkpoint on val CIDEr, AdamW with warmup and cosine decay, label smoothing 0.1 | beam 3, lp 0.5 | 0.9722 [0.9520, 0.9925] | +0.0696 [+0.0547, +0.0846] vs B |
| 5 | Run D (`run_d`) | Frozen CLIP ViT-B/32 image features instead of InceptionV3 | beam 5, lp 0.5 | **1.1561 [1.1345, 1.1775]** | +0.1839 [+0.1663, +0.2014] vs C |
| | | **All steps: Run D vs Run A** | | | **+0.4531 [+0.4342, +0.4729]** |

Run B's gain splits into the data pipeline alone (greedy vs greedy, +0.1260 [+0.1112, +0.1409]) and beam search
(+0.0737 [+0.0594, +0.0876] on Run B). The model is the 2024 one (10.0–10.3M parameters) in every final run; the
larger Transformer tried in Step 4 (C4) did worse and was dropped.

## Runs

| Run | Change from the previous run | Params | Epochs run (best) | Checkpoint chosen on |
|---|---|---|---|---|
| `run_a` | The 2024 notebook's model and recipe, ported to PyTorch: frozen InceptionV3 8×8 grid features, 1-layer Transformer encoder and decoder; 70,000 captions sampled from Karpathy train, image augmentation, vocabulary from the sample, Adam 1e-3, greedy decoding. Only fixes: a seed, Karpathy train as the source, one `fit()` call | 10.3M | 11 (8) | val loss (own 20% split) |
| `run_b` | Fixed data pipeline: all 113,287 train images with 5 captions each per epoch, no augmentation, train-only vocabulary (10,092 words), 20-word cap; same model and optimizer. Cut short by a Windows Update restart during epoch 13; the epoch-12 checkpoint was kept | 10.3M | 12 (12) | val loss |
| `run_c1` | Choose the checkpoint and early-stop on greedy val CIDEr | 10.3M | 12 (9) | val CIDEr |
| `run_c2` | AdamW (weight decay 0.01), 2,000 warmup steps, cosine decay over 12 epochs | 10.3M | 12 (11) | val CIDEr |
| `run_c3` | Label smoothing 0.1 | 10.3M | 12 (12) | val CIDEr |
| `run_c4` | Pre-norm Transformer (d_model 512, 8 heads, 1 encoder and 3 decoder layers, dropout 0.1), C3's recipe | 22.0M | 12 (12) | val CIDEr |
| `run_d` | Run C (`run_c3`: same model and recipe) with frozen CLIP ViT-B/32 image features instead of InceptionV3: the vision tower's last hidden state, 50 tokens × 768 (class token + 7×7 patches), 224×224 input | 10.0M | 12 (12) | val CIDEr |

Beam search: beam size 3 or 5, length penalty 0, 0.5 or 1 (`scripts/sweep_val.sh`); the best setting on val is shown.
Run D has 9,985,132 parameters vs 10,315,372: the same model, with a smaller input layer for 768-dim features.

## Test (Karpathy test, 5,000 images)

| Run | Decoding | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr [95% CI] |
|---|---|---|---|---|---|---|---|---|
| `run_a` | greedy | 0.6592 | 0.4730 | 0.3256 | 0.2214 | 0.2095 | 0.4736 | 0.7030 [0.6866, 0.7199] |
| `run_b` | greedy | 0.6860 | 0.5076 | 0.3598 | 0.2529 | 0.2299 | 0.4972 | 0.8290 [0.8110, 0.8472] |
| `run_b` | beam 5, lp 0.5 | 0.6982 | 0.5260 | 0.3898 | 0.2900 | 0.2412 | 0.5150 | 0.9027 [0.8831, 0.9218] |
| Run C (`run_c3`) | greedy | 0.7102 | 0.5354 | 0.3885 | 0.2793 | 0.2420 | 0.5180 | 0.9146 [0.8955, 0.9340] |
| Run C (`run_c3`) | beam 3, lp 0.5 | 0.7219 | 0.5520 | 0.4136 | 0.3096 | 0.2511 | 0.5302 | 0.9722 [0.9520, 0.9925] |
| Run D (`run_d`) | greedy | 0.7615 | 0.5966 | 0.4479 | 0.3316 | 0.2681 | 0.5544 | 1.1003 [1.0798, 1.1211] |
| **Run D (`run_d`)** | **beam 5, lp 0.5** | **0.7663** | **0.6082** | **0.4704** | **0.3618** | **0.2769** | **0.5671** | **1.1561 [1.1345, 1.1775]** |

Run C is `run_c3`, chosen on val among C1–C4 and scored on test once (2026-12-14). C1, C2 and C4 are not scored on test.
Run D is `run_d`, scored on test once (2026-12-14), with greedy decoding and the decoding chosen on val (beam 5, lp 0.5).

## Val (Karpathy val, 5,000 images)

Val chose both the checkpoint and the decoding, so these numbers are slightly optimistic.

| Run | Decoding | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr |
|---|---|---|---|---|---|---|---|---|
| `run_a` | greedy | 0.6627 | 0.4756 | 0.3249 | 0.2184 | 0.2102 | 0.4755 | 0.6987 |
| `run_b` | greedy | 0.6871 | 0.5105 | 0.3616 | 0.2538 | 0.2310 | 0.4996 | 0.8176 |
| `run_b` | beam 5, lp 0.5 | 0.6962 | 0.5216 | 0.3829 | 0.2829 | 0.2395 | 0.5113 | 0.8790 |
| `run_c1` | greedy | 0.6940 | 0.5177 | 0.3700 | 0.2612 | 0.2306 | 0.5030 | 0.8344 |
| `run_c1` | beam 3, lp 1 | 0.6888 | 0.5129 | 0.3736 | 0.2726 | 0.2390 | 0.5086 | 0.8632 |
| `run_c2` | greedy | 0.7093 | 0.5350 | 0.3883 | 0.2794 | 0.2408 | 0.5147 | 0.8989 |
| `run_c2` | beam 3, lp 0.5 | 0.7174 | 0.5449 | 0.4050 | 0.3006 | 0.2477 | 0.5254 | 0.9364 |
| `run_c3` | greedy | 0.7093 | 0.5372 | 0.3918 | 0.2813 | 0.2423 | 0.5181 | 0.9070 |
| `run_c3` | beam 3, lp 0.5 | 0.7216 | 0.5502 | 0.4116 | 0.3082 | 0.2497 | 0.5285 | 0.9494 |
| `run_c4` | greedy | 0.7058 | 0.5308 | 0.3855 | 0.2782 | 0.2393 | 0.5147 | 0.8842 |
| `run_c4` | beam 3, lp 1 | 0.6964 | 0.5251 | 0.3900 | 0.2903 | 0.2496 | 0.5225 | 0.9282 |
| `run_d` | greedy | 0.7642 | 0.6024 | 0.4536 | 0.3363 | 0.2697 | 0.5575 | 1.0915 |
| **`run_d`** | **beam 5, lp 0.5** | **0.7682** | **0.6095** | **0.4721** | **0.3637** | **0.2774** | **0.5680** | **1.1357** |

## Paired differences in CIDEr (95% CI)

| Comparison | Split | Decoding | Difference |
|---|---|---|---|
| B − A | test | greedy | +0.1260 [+0.1112, +0.1409] |
| B beam − B greedy | test | beam 5 lp 0.5 vs greedy | +0.0737 [+0.0594, +0.0876] |
| B beam − A | test | beam 5 lp 0.5 vs greedy | +0.1997 [+0.1828, +0.2163] |
| Run C − B | test | greedy | +0.0856 [+0.0713, +0.0999] |
| Run C − B | test | best beam each (beam 3 lp 0.5 vs beam 5 lp 0.5) | +0.0696 [+0.0547, +0.0846] |
| Run C beam − Run C greedy | test | beam 3 lp 0.5 vs greedy | +0.0576 [+0.0456, +0.0695] |
| Run C beam − A | test | beam 3 lp 0.5 vs greedy | +0.2693 [+0.2524, +0.2861] |
| Run D − Run C | test | greedy | +0.1857 [+0.1689, +0.2029] |
| Run D − Run C | test | best beam each (beam 5 lp 0.5 vs beam 3 lp 0.5) | +0.1839 [+0.1663, +0.2014] |
| Run D beam − Run D greedy | test | beam 5 lp 0.5 vs greedy | +0.0558 [+0.0415, +0.0704] |
| Run D beam − A | test | beam 5 lp 0.5 vs greedy | +0.4531 [+0.4342, +0.4729] |
| C1 − B | val | greedy | +0.0169 [+0.0026, +0.0309] |
| C1 − B | val | best beam each | −0.0158 [−0.0300, −0.0013] |
| C2 − B | val | greedy | +0.0813 [+0.0671, +0.0958] |
| C2 − C1 | val | greedy | +0.0645 [+0.0501, +0.0792] |
| C2 − B | val | best beam each | +0.0574 [+0.0424, +0.0726] |
| C3 − C2 | val | greedy | +0.0081 [−0.0049, +0.0211] |
| C3 − C2 | val | best beam each | +0.0130 [−0.0010, +0.0270] |
| C3 − B | val | best beam each | +0.0704 [+0.0552, +0.0856] |
| C4 − C3 | val | greedy | −0.0228 [−0.0365, −0.0092] |
| C4 − C3 | val | best beam each | −0.0212 [−0.0366, −0.0059] |
| C4 − C2 | val | best beam each | −0.0082 [−0.0228, +0.0064] |
| D − C3 | val | greedy | +0.1845 [+0.1675, +0.2015] |
| D − C3 | val | best beam each | +0.1863 [+0.1678, +0.2045] |

Reports: `runs/run_b/bootstrap_test.txt`, `runs/run_c3/bootstrap_test.txt`, `runs/run_c2/bootstrap_val.txt`, `runs/run_c4/bootstrap_val.txt`, `runs/run_d/bootstrap.txt`,
`runs/run_d/bootstrap_test_beam_vs_greedy.txt`.

## Caption variety (val, best decoding)

Distinct = share of the 5,000 captions that are unique; copied = share identical to a training caption.

| Run | Decoding | Mean length (words) | Distinct | Copied from train |
|---|---|---|---|---|
| `run_a` | greedy | 9.48 | 0.460 | 0.257 |
| `run_b` | beam 5, lp 0.5 | 9.33 | 0.479 | 0.558 |
| `run_c2` | beam 3, lp 0.5 | 9.42 | 0.628 | 0.502 |
| `run_c3` | beam 3, lp 0.5 | 9.38 | 0.624 | 0.523 |
| `run_c4` | beam 3, lp 1 | 9.93 | 0.573 | 0.568 |
| `run_d` | beam 5, lp 0.5 | 9.38 | 0.651 | 0.519 |

## Published results, for context only

These numbers are copied from the papers (arXiv versions, read 2026-12-15); they were **not** produced or reproduced
here. All are single models on the Karpathy test split, trained with cross-entropy unless marked, and printed ×100 as
in the papers. Image features, decoder size, training length, tuning and seeds differ from this repo (the SCST paper
reports the best of 4 seeds, for example), so they are not a ranking.

| Paper | Model | Image features | Training, decoding | BLEU-4 | METEOR | CIDEr |
|---|---|---|---|---|---|---|
| Xu et al., 2015, *Show, Attend and Tell* (Table 1) | LSTM with soft attention | VGG conv features, 14×14×512, not fine-tuned | cross-entropy; decoding not stated | 24.3 | 23.90 | not reported |
| Rennie et al., 2017, *Self-critical Sequence Training* (Table 4) | Att2in (LSTM with attention) | ResNet-101 grid, 14×14×2048 | cross-entropy, beam | 31.3 | 26.0 | 101.3 |
| Rennie et al., 2017 (Table 4) | Att2in | ResNet-101 grid, 14×14×2048 | **SCST** (CIDEr reward), beam | 33.3 | 26.3 | 111.4 |
| Anderson et al., 2018, *Bottom-Up and Top-Down Attention* (Table 1) | their ResNet baseline | ResNet-101 grid, 10×10 | cross-entropy, beam 5 | 33.4 | 26.1 | 105.4 |
| Anderson et al., 2018 (Table 1) | Up-Down | Faster R-CNN regions (ResNet-101, Visual Genome) | cross-entropy, beam 5 | 36.2 | 27.0 | 113.5 |
| Anderson et al., 2018 (Table 1) | Up-Down | Faster R-CNN regions | **CIDEr optimization**, beam 5 | 36.3 | 27.7 | 120.1 |
| Mokady et al., 2021, *ClipCap* (Table 1) | Transformer mapping network + frozen GPT-2 (43M trained parameters) | frozen CLIP image encoder (variant not stated) | cross-entropy; decoding not stated | 33.53 | 27.45 | 113.08 |

For reference, Run D on the same ×100 scale: BLEU-4 36.18, METEOR 27.69, CIDEr 115.61 (beam 5, lp 0.5;
cross-entropy only, one seed, 10.0M trained parameters, CLIP ViT-B/32 frozen).

## Limitations and what was not done

- **One seed per run.** The confidence intervals cover the choice of test images, not training randomness; a
  second seed could move a run by more than the smaller gaps (C3 vs C2, for example).
- **SCST was written but never run.** `src/scst.py` and `src/cider_reward.py` are unit-tested
  (`tests/test_scst.py`), but no result here comes from SCST (decision of 2026-12-14: finish with Run D).
- Run D's val CIDEr was still rising at its last epoch (12); longer training is untested.
- C4 (the larger Transformer) was tried only at C2's peak learning rate (1e-3); a lower one is untested.
- The image backbones are frozen and computed on the fly from the JPEGs (no disk space for a feature cache), so
  each image batch is reused for 5 caption steps (as in the Keras example). Fine-tuning the backbone is untested.
- No SPICE scores, no LSTM baseline, no demo app.

## Notes per step

- **Run C = `run_c3`**: the 2024 model trained with AdamW, warmup and cosine decay, label smoothing 0.1, the
  checkpoint chosen on val CIDEr, decoded with beam 3 and length penalty 0.5. Test CIDEr 0.9722 [0.9520, 0.9925]:
  +0.070 over Run B's best and +0.269 over the 2024 recipe (Run A, 0.7030), with the same model size (10.3M).
- C1 was mixed (better greedy, worse beam) and was kept by a rule fixed before it ran. C2 gave the largest gain of
  Step 4. C3's gain is small (the CI touches 0) and was kept by a rule fixed before it ran.
- C4, a larger Transformer, did worse than C3 despite a lower val loss (2.282 vs 2.401), with less varied captions. It
  used C2's peak learning rate (1e-3); a lower one is untested.
- **Run D = `run_d`**: Run C with one change, frozen CLIP ViT-B/32 features instead of InceptionV3. Test CIDEr
  1.1561 [1.1345, 1.1775] with beam 5 and length penalty 0.5: +0.184 over Run C and +0.453 over the 2024 recipe
  (Run A), with the same 2024 model (10.0M parameters). Its greedy captions alone (1.1003) beat Run C's best beam.
- Run D's val CIDEr was still rising at the last epoch (1.0868 at epoch 11, 1.0915 at 12); longer training is untested.
- The val sweep's top three decodings for Run D are within 0.001 of each other (beam 5 lp 0.5 1.1357, beam 5 lp 1
  1.1355, beam 3 lp 0.5 1.1347); beam 5 lp 0.5 was picked by the rule fixed before the run (highest val CIDEr).
