# 麻将波特

应付课程的产物，使用纯粹的 vibe coding 完成。因此，除本份 README 以外，本项目的每一个字节都是 GPT 的手笔，不保证有任何实际意义。代码以 The Unlicense 协议开源，各位可以随意使用。

接下来是 GPT 生成的原始 README，以供参考：

## GPT 如是说

This repository contains the V5 Botzone submission package for Chinese Standard Mahjong.

V5 is the stable rich-feature policy selected after comparing V3, V4, V5 and a later larger V6 experiment. V6 was stronger against V3/V4 but did not reliably beat V5 head-to-head and had higher memory risk, so V5 remains the recommended stable submission.

### Files

- `botzone/` - Botzone source files: `agent.py`, `feature.py`, `model.py`, `__main__.py`.
- `release/botzone_v5.zip` - upload this code package to Botzone.
- `release/v5_best.pkl` - upload/place this model checkpoint as `/data/v5/v5_best.pkl`.
- `reports/` - local evaluation reports used for this release.
- `docs/botzone_v3_reference.zip` - frozen V3 reference package kept for protocol comparison.
- `docs/TECHNIQUES.md` - short Chinese summary of the techniques used in V5.
- `SHA256SUMS` - hashes for the release artifacts.

### Botzone Usage

Upload `release/botzone_v5.zip` as the bot code package.

Place the checkpoint at:

```text
/data/v5/v5_best.pkl
```

The runtime also checks a few compatible fallback paths, including `/data/V5/v5_best.pkl` and old rich-v1 paths under `/data/v4`, but `/data/v5/v5_best.pkl` is the intended path.

### Model

- Input feature schema: `rich_v1`, shape `24x4x9`.
- Network: `RichV1Policy(width=128, blocks=4, dropout=0.08)`.
- Output: 235 action logits.
- Decision: model logits + hard legal action mask.
- Planner: disabled for V5.
- Ensemble: disabled for V5.

The Botzone entrypoint lazy-loads the model after initialization and falls back to a legal masked action if the checkpoint is missing or model inference fails. This avoids empty-stdout RE on startup.

### Evaluation Summary

Single rich/V5 seat against three V3 seats, seat-rotated:

| Setting | Episodes | Seed | Reward Delta | Terminal Games | Illegal Actions |
| --- | ---: | ---: | ---: | ---: | ---: |
| V5 vs V3 | 200 | 20260617 | +9.14 | 191/200 | 0 |
| V5 vs V3 | 80 | 20260618 | +5.20 | 77/80 | 0 |
| V5 vs V3 | 80 | 20260619 | +2.13 | 73/80 | 0 |
| V5 vs V3 | 80 | 20260620 | +2.12 | 78/80 | 0 |
| V5 vs V3 | 80 | 20260621 | +12.83 | 78/80 | 0 |

V4 was not selected because it was larger, more variable, and not consistently better than V5. A later V6 big model was not selected as the stable release because it was roughly 55 MB, closer to the memory limit, and did not reliably beat V5 in head-to-head tests.

### Environment Notes

Botzone is treated as:

- Python 3.6
- PyTorch 1.8.0 CPU

Avoid using PyTorch serialization features that require newer PyTorch. The included checkpoint is saved in a PyTorch 1.8-friendly legacy pickle format.

### Artifact Hashes

See `SHA256SUMS`. The checkpoint file is intentionally committed in this release folder so the Botzone package can be reproduced directly.
