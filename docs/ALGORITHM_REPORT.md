# Rich V2 Teacher Algorithm Report

## Overview

The submitted model is `rich_v2_teacher`, a supervised policy network for Chinese Standard Mahjong. It maps a Botzone game state to logits over the fixed 235-action space:

- `Pass`: 1 action
- `Hu`: 1 action
- `Play`: 34 actions
- `Chi`: 63 actions
- `Peng`: 34 actions
- `Gang`: 34 actions
- `AnGang`: 34 actions
- `BuGang`: 34 actions

Illegal actions are removed by a hard action mask in both training and inference. The final action is the highest masked logit.

## Model Architecture

The policy is a residual convolutional network over an `80 x 4 x 9` feature tensor:

- input channels: 80
- convolution width: 256
- residual blocks: 8
- dropout: 0.08 in the final clean-polish stage
- output: 235 logits

Each residual block has two `3 x 3` convolution layers with batch normalization and ReLU. The head flattens the `256 x 4 x 9` tensor, applies dropout, a 512-unit hidden layer, another dropout, and the final 235-way linear layer.

## Feature Design

`rich_v2` keeps `rich_v1` as the first 24 channels, then adds 56 cheap, deterministic channels. These features were chosen to fit Botzone's single-core CPU constraints.

Main feature groups:

- hand count, pair/triplet/quad maps, and local sequence connectivity
- self and opponent packs, discards, visible tile counts, remaining tile estimates
- legal action type flags and per-tile legal play/call/kong maps
- opponent-position features for left, across, and right players
- genbutsu-style opponent discard indicators
- wall remaining, pack count, discard count, closed/open hand flags
- Botzone rule context: self draw, response to discard, after-call play, about-kong, wall-last, multi-Hu priority approximation

The feature builder avoids online shanten search, fan search per candidate, large ensembles, and hidden-information features.

## Training Method

Training is behavior cloning on parsed Botzone game logs. `preprocess_rich_v2.py` reconstructs each player's public observation stream with `FeatureAgent`, converts each decision state into an `80 x 4 x 9` tensor, saves the legal action mask, and records the human/expert action label.

The loss is masked cross entropy with optional legal-action label smoothing. Training uses suit permutation augmentation for the three numbered suits, and the augmentation remaps the observation tensor, action mask, and action label together.

Final staged plan:

- stage 1 augmented warmup: 5 epochs, LR `3e-4`, dropout `0.20`, label smoothing `0.03`
- stage 2 augmented refine: 4 epochs, LR `8e-5`, dropout `0.14`, label smoothing `0.015`
- stage 3 clean polish: 3 epochs, LR `2e-5`, dropout `0.08`, label smoothing `0.0`

The final checkpoint is `model/checkpoint_rich_v2/stage3_clean_polish/best.pkl`, exported here as `model/rich_v2_teacher.pt`.

## Optimizations

- Hard action masking is applied inside the model forward pass, preventing illegal actions from winning argmax.
- Inference uses lazy loading so Botzone initialization does not load the network before the first real decision.
- Runtime sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and PyTorch thread count to one for the judge's CPU environment.
- The model keeps a single forward pass and avoids online planning in the submitted teacher.
- Multiple model paths are supported so local runs and Botzone `/data/...` layouts both work.
- Fallback logic returns a legal action if model loading or forward inference fails.

## Innovations

The main improvement over the older V5/V6 lines is the state schema rather than a larger search algorithm. `rich_v2` adds rule-aware, opponent-aware, and safety-aware maps while preserving the same action space and a simple CPU inference path.

Notable design choices:

- Prefix-compatible `rich_v1` channels allow comparison and distillation across versions.
- Cheap rule-context channels expose situations such as self draw, response, rob-kong relevance, and wall-last without expensive online calculation.
- Suit permutation augmentation respects both legal mask and action label, preventing invalid augmented labels.
- Evaluation treats illegal actions as a first-class metric, not only reward.

## Results And Observations

Training completed on 2026-06-22. The best validation accuracy recorded for ordinary `rich_v2` was `0.8988602006779753`, with validation illegal actions `0`.

Mixed-table checks:

- vs V5 no-planner, 200 episodes, seed `20260624`: reward delta `+0.9000`, illegal actions `0`, terminal games `194/200`
- vs V6-planner, 200 episodes, seed `20260625`: reward delta `+3.7467`, illegal actions `0`, terminal games `197/200`
- Botzone-protocol smoke vs random external environment: invalid games `0`

Interesting observations:

- Planner rules copied from earlier V6 experiments did not improve `rich_v2`; the stronger feature schema already captures much of that context.
- Outcome-weighted behavior cloning was not clearly more stable than ordinary behavior cloning.
- CPU mixed-table evaluation is much slower when several teacher-scale models play at once; this makes small CPU samples noisy and motivates GPU/offline screening plus Botzone-protocol smoke checks.
- Illegal-action rate stayed at zero in the reported evaluations, confirming that hard masking is essential and effective.

## Open Research Plan

Promising next steps:

- Tune a planner specifically for `rich_v2`, with only small legal-mask-preserving biases.
- Distill the teacher into a smaller student for lower CPU latency while preserving `rich_v2` policy behavior.
- Add opponent-pool training or evaluation with more diverse external bots, because one-candidate-vs-three-baseline tables can overestimate robustness.
- Explore conservative RL fine-tuning only after adding KL/behavior-cloning anchors and mixed-table acceptance gates.
- Add calibrated uncertainty or margin-based pass/call thresholds for risky response states.
- Benchmark additional cheap features such as discard danger by phase and player-specific suit pressure.

## File Map

- Runtime inference: `runtime/__main__.py`, `runtime/model.py`, `runtime/feature.py`, `runtime/rich_feature.py`, `runtime/rich_feature_v2.py`
- Training: `training/preprocess_rich_v2.py`, `training/supervised_rich_v2.py`, `training/rich_v2_stage_job.py`
- Evaluation: `evaluation/evaluate_any_matchup.py`, `evaluation/evaluate_botzone_external.py`
- Model: `model/rich_v2_teacher.pt`
