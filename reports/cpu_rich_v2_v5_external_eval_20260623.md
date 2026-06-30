# CPU Rich V2 vs V5 / External Mixed Eval 2026-06-23

Goal: explain why Botzone `rich_v2` rating may be below V5 by running CPU-only checks closer to Botzone constraints.

No GPU is used.

## Completed Results

### Internal Head-to-Head Shape

These use `SL/evaluate_any_matchup.py`: one candidate seat against three identical baseline seats, seat-rotated.

| Match | Episodes | Reward delta | Candidate avg | Baseline avg | Best rate | Worst rate | Illegal | Duration |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rich_v2` vs 3x `V5` | 4 | +30.6667 | +23.0000 | -7.6667 | 0.50 | 0.00 | 0 | 213.218s |
| `V5` vs 3x `rich_v2` | 4 | +8.6667 | +6.5000 | -2.1667 | 0.25 | 0.50 | 0 | 455.492s |

Interpretation: 4 episodes are far too noisy, but this does not show a simple local collapse where `rich_v2` is consistently worse than V5. The reverse setup is slower because three seats run `rich_v2` on CPU.

### True Botzone-Protocol Mixed Table Smoke

Four different bots in the same table using the external Botzone-like environment:

- `rich_v2`
- `V5`
- `ai4_eff0`
- `ai4_eff1`

One-episode smoke:

| Bot | Reward |
|---|---:|
| `rich_v2` | +35 |
| `V5` | -8 |
| `ai4_eff0` | -19 |
| `ai4_eff1` | -8 |

Invalid games: 0. Crashed games: 0. Duration: 265.199s for 103 steps.

Interpretation: protocol works, but true mixed external eval is slow on one CPU. Need more episodes before using it as a strength estimate.

## Early Hypotheses

- Botzone rating may be dominated by pool/opponent distribution and variance rather than pure V5 head-to-head.
- `rich_v2` is much heavier on single-core CPU. If Botzone response timing is tight or startup/storage path loading is imperfect, rating may suffer even when local policy quality is decent.
- Previous GPU/internal eval was mostly one-candidate-vs-three-baseline. Real mixed tables can change call/discard distribution, so true four-bot mixed tables are necessary.

## Next Running Eval

Run 4 episodes of true Botzone-protocol mixed table with seat rotation:

`rich_v2`, `V5`, `ai4_eff0`, `ai4_eff1`.

