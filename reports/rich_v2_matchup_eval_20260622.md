# Rich V2 Matchup Evaluation - 2026-06-22

## Goal

Evaluate ordinary `rich_v2` and outcome-weighted `rich_v2` teachers against V5
and V6-planner with the same mixed-table seat-rotated evaluator.

## Candidates

- Ordinary rich_v2:
  `SL/model/checkpoint_rich_v2/stage3_clean_polish/best.pkl`
- Outcome-weighted rich_v2:
  `SL/model/checkpoint_rich_v2_weighted/stage3_clean_polish/best.pkl`

Both use width `256`, blocks `8`, candidate planner disabled.

## Baselines

- V5 no-planner: `/root/hw9/v5_best.pkl`, width `128`, blocks `4`
- V6-planner: `/root/hw9/v6_best.pkl`, width `256`, blocks `8`, planner enabled

## Smoke

- `py_compile`: passed
- 2-episode GPU smoke vs V5: completed with illegal_actions `0`

## Results

- Seed `20260622`, 80 episodes:
  - ordinary vs V5 no-planner: reward_delta `+5.3667`, illegal `0`
  - ordinary vs V6-planner: reward_delta `+8.9000`, illegal `0`
  - weighted vs V5 no-planner: reward_delta `+1.8167`, illegal `0`
  - weighted vs V6-planner: reward_delta `+3.6667`, illegal `0`

Multi-seed continuation pending.
- 80-episode multi-seed summary:
  - ordinary vs V5 no-planner, seeds `20260622/23/24/25`:
    `+5.3667 / +3.7167 / +1.9333 / +7.0500`
  - ordinary vs V6-planner, seeds `20260622/23/24/25`:
    `+8.9000 / +2.8000 / +2.4167 / -0.0667`
  - weighted vs V5 no-planner, seeds `20260622/23/24/25`:
    `+1.8167 / +10.3833 / +5.9333 / +7.0833`
  - weighted vs V6-planner, seeds `20260622/23/24/25`:
    `+3.6667 / +4.6833 / -2.1667 / +2.5500`
  - illegal_actions: `0` for all runs

- 200-episode confirmations:
  - ordinary vs V5 no-planner, seed `20260624`:
    reward_delta `+0.9000`, terminal_games `194/200`, illegal `0`
  - ordinary vs V6-planner, seed `20260625`:
    reward_delta `+3.7467`, terminal_games `197/200`, illegal `0`
  - weighted vs V5 no-planner, seed `20260622`:
    reward_delta `+0.9667`, terminal_games `189/200`, illegal `0`
  - weighted vs V6-planner, seed `20260624`:
    reward_delta `-1.1467`, terminal_games `197/200`, illegal `0`

## Conclusion

Ordinary `rich_v2` is currently the more stable teacher. It is positive against
V5 in all four 80-episode seeds and remains positive in the 200-episode V5
confirmation. Against V6-planner it had one near-zero 80-episode seed, but the
200-episode confirmation on that weakest seed turned positive.

Outcome-weighted `rich_v2` is not a clear upgrade. It has some very strong
positive seeds against V5, but it remains unstable against V6-planner: the weak
seed stayed negative in the 200-episode confirmation.
