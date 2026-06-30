# Rich V2 Features - 2026-06-22

## Purpose

Add stronger hand-shape, opponent-position, action-context, and tile-availability
signals without changing the action space or Botzone protocol. This line is
separate from the active `hybrid_v1` training run so later stages of that run
do not accidentally load changed code.

Botzone inference constraint from the user: the judge runs Ubuntu 16.04 x86-64
VMs with only one usable CPU core. Multithreading can run but gives no speed
benefit. Therefore v2 should prefer fixed-size counters and tile maps, and
avoid online shanten search or per-candidate simulations in the submitted bot.

## Schema

- Name: `rich_v2`
- Shape: `80x4x9`
- Prefix compatibility: channels `0..23` are exactly `rich_v1`
- New channels: `24..79`

## New Channel Groups

Hand structure:

- `hand_presence`
- `hand_pair`
- `hand_triplet`
- `hand_quad`
- `hand_left_neighbor`
- `hand_right_neighbor`
- `hand_nearby_density`

Legal action context:

- `legal_play`
- `legal_call_tile`
- `legal_kong_tile`

Opponent-position information:

- left/across/right opponent discards
- left/across/right opponent packs
- aggregate discard count
- aggregate pack count
- opponent-discarded tile indicator

Tile availability and static identity:

- `dead_tile`
- `scarce_tile`
- `live_tile`
- `terminal_tile`
- `honor_tile`

Single-core-friendly summary features:

- hand suit count, unique tile count by suit, pair count by suit
- visible tile count by suit and remaining count by suit
- wall remaining by relative player
- pack count and discard count by relative player
- legal action count and available action-type flags
- closed-hand flag
- per-tile genbutsu count across opponents
- all-opponent genbutsu marker
- candidate nearby-density map for simple sequence connectivity
- exact single/two-copy hand maps

Botzone rule-context features:

- self-draw context
- response-to-discard context
- after Chi/Peng call context
- about-kong / rob-kong-relevant context
- wall-last context
- legal Hu/Pass/Play/Chi/Peng/Gang/BuGang flags
- relative tile source
- approximate Hu priority after discarder for multi-Hu ordering
- open-hand context
- early/mid/late/end wall phase

## Files

- `SL/rich_feature_v2.py`
- `SL/rich_augment_v2.py`
- `SL/preprocess_rich_v2.py`
- `SL/rich_dataset_v2.py`
- `SL/supervised_rich_v2.py`

## Smoke Results

CPU-only checks:

- `py_compile`: passed
- `data_rich_v2_smoke`: 8 matches, 477 samples
- Sample shape: `80x4x9`
- Extra-channel nonzero density on first match: about `0.3017`
- Rule-context channel nonzero density on first match: about `0.2318`
- Suit augmentation legality: `mask[act]` violations `0/300`
- Tiny rich_v2 train/validate: completed, illegal actions `0`

## Cheap Feature Rule

Allowed for submitted-model candidates:

- O(34) tile counters
- O(number of legal actions) flags
- O(4 players) wall/discard/pack summaries
- Fixed small loops over suits/ranks

Avoid in submitted-model candidates unless benchmarked safe:

- shanten search per state
- per-candidate discard simulation
- fan/role search outside the existing legal `Hu` check
- large online ensembles

## Next Step

Do not interrupt the active `hybrid_v1` run. After it finishes and is evaluated,
we can choose one of these v2 paths:

1. Train a V5-size rich_v2 student directly.
2. Train a new hybrid_v2 teacher using rich_v2 as the rich branch.
3. Distill hybrid_v2 teacher into a V5-size rich_v2 student for Botzone.
