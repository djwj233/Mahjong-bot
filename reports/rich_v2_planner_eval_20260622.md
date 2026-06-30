# Rich V2 Planner Evaluation - 2026-06-22

## Goal

Check whether the existing lightweight planner improves ordinary `rich_v2` or
outcome-weighted `rich_v2`, especially against V6-planner weak seeds.

## Candidates

- ordinary rich_v2 + planner:
  `SL/model/checkpoint_rich_v2/stage3_clean_polish/best.pkl`
- weighted rich_v2 + planner:
  `SL/model/checkpoint_rich_v2_weighted/stage3_clean_polish/best.pkl`

Both use width `256`, blocks `8`.

## Baselines

- V5 no-planner: `/root/hw9/v5_best.pkl`, width `128`, blocks `4`
- V6-planner: `/root/hw9/v6_best.pkl`, width `256`, blocks `8`

## Results

- Ordinary rich_v2 + planner vs V6-planner, seeds `20260622/23/24/25`:
  `+8.9000 / +2.8000 / +1.8167 / -0.0667`
  - average: `+3.3625`
  - illegal_actions: `0`
- Ordinary rich_v2 + planner vs V5 no-planner, seeds `20260622/23/24/25`:
  `+5.3667 / +3.5167 / +2.8333 / +6.4833`
  - average: `+4.5500`
  - illegal_actions: `0`
- Weighted rich_v2 + planner vs V6-planner, seeds `20260622/23/24/25`:
  `+4.1500 / +4.6667 / -2.9500 / +2.4000`
  - average: `+2.0667`
  - illegal_actions: `0`
- Weighted rich_v2 + planner vs V5 no-planner, seeds `20260622/23/24/25`:
  `+1.6833 / +9.9167 / +4.8000 / +7.0833`
  - average: `+5.8708`
  - illegal_actions: `0`

## Comparison To No-Planner

- Ordinary rich_v2 no-planner vs V6-planner:
  `+8.9000 / +2.8000 / +2.4167 / -0.0667`
- Weighted rich_v2 no-planner vs V6-planner:
  `+3.6667 / +4.6833 / -2.1667 / +2.5500`

The current planner does not improve the weak V6-planner seeds. It slightly
hurts ordinary rich_v2 on seed `20260624` and hurts weighted rich_v2 on the
already weak seed `20260624`.

## Conclusion

Keep ordinary rich_v2 no-planner as the preferred teacher for now. If planner is
used later, it should be retuned specifically for rich_v2 instead of copied
unchanged from the V6-planner setting.
