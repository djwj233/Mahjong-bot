# Rich V2 Training - 2026-06-22

## Goal

Train a stronger `rich_v2` policy using the new `80x4x9` feature schema. This
line runs in parallel at the preparation level with the current V5-size
distillation. After distillation releases the GPUs, ordinary rich_v2 is planned
to run on GPU `0,1` while the outcome-weighted variant runs on GPU `2,3`.

## Why Rich V2

The `hybrid_v1` teacher is strong against V3/V4/V5 but not a stable winner over
V6-planner. `rich_v2` adds cheap Botzone-rule and single-core-friendly context
features while preserving the 235-action space and hard mask.

## Feature Schema

- Input: `80x4x9`
- Prefix: first 24 channels are `rich_v1`
- Additional features:
  - hand shape and connectivity
  - per-opponent discards/packs
  - visible/dead/scarce/live tile maps
  - legal action type flags
  - wall/discard/pack count summaries
  - self-draw / response / about-kong / wall-last contexts
  - relative tile source and approximate multi-Hu priority

## Training Plan

Stage 1: augmented warmup

- Width `256`, blocks `8`
- Epochs `5`
- LR `3e-4`
- Dropout `0.20`
- Label smoothing `0.03`

Stage 2: augmented refine

- Epochs `4`
- LR `8e-5`
- Dropout `0.14`
- Label smoothing `0.015`

Stage 3: clean polish

- Epochs `3`
- LR `2e-5`
- Dropout `0.08`
- Label smoothing `0.0`

## Reward Design

This is supervised learning, not RL. There is no environment reward. Loss is
hard-label masked cross entropy with optional legal-action label smoothing.

## Pre-Training State

- `rich_v2` smoke data: 8 matches / 477 samples
- Smoke shape: `80x4x9`
- Augmentation `mask[act]` violations: `0/300`
- Tiny CPU training illegal actions: `0`

## Runtime

- Full data preprocessing: running in `screen rich_v2_preprocess_20260622`
- GPU training start: queued after distillation PID `244823` and
  `data_rich_v2_full/meta.json`
- Logs: `SL/data_rich_v2_full/preprocess.log`,
  `SL/model/checkpoint_rich_v2_wait.log`,
  `SL/model/checkpoint_rich_v2/driver.stdout`

## Results

- Training completed at `2026-06-22 20:54`.
- Final checkpoint:
  `SL/model/checkpoint_rich_v2/stage3_clean_polish/best.pkl`
- Stage 1 final validation:
  - acc: `0.8512712885263368`
  - illegal: `0`
- Stage 2 final validation:
  - acc: `0.8728915069850458`
  - illegal: `0`
- Stage 3 final / best validation:
  - acc: `0.8988602006779753`
  - illegal: `0`

## Follow-Up Validation

After training:

1. Evaluate rich_v2 policy against V5 and V6-planner.
2. If it beats or matches hybrid teacher signals, consider distilling/planner
   tuning.
3. Any Botzone candidate must pass single-core CPU smoke.
