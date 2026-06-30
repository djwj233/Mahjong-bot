# Botzone Rules Notes - 2026-06-22

Source: `/root/hw9/麻将规则.md`

## Important Rule Constraints

- Botzone game is one table / one hand, with random prevalent wind.
- 0号玩家为庄家，座位按东南西北逆时针排列。
- 国标麻将 8 番起胡。错和、非法动作或未到 8 番胡会直接 -30，其他玩家 +10。
- 一盘只能有一位和牌者。多人同时胡时，从放铳者逆时针方向顺序在前者优先。
- 鸣牌优先级：碰/杠 高于 吃。
- 吃只能吃上家，碰/明杠可以来自任意其他家。
- 明杠、补杠、暗杠时机不同；暗杠后其他玩家不知道具体暗杠牌。
- 正常得分中，自摸和点炮的收益/损失结构不同。

## Current Code Alignment

- Current action space remains 235 over 34 tile types.
- Current `FeatureAgent` uses `MahjongFanCalculator` to check legal Hu and
  enforces 8 番起胡 through the library.
- Current data search found no `H1-H8` flower tiles in `SL/data/data.txt`, so
  flowers should not be added to model action/tile space unless future data
  proves otherwise.
- Current hard-mask policy is especially important because illegal action and
  wrong Hu are both catastrophic.

## Feature Implications

Cheap features worth keeping or adding:

- seat wind and prevalent wind
- relative seat / tile source
- legal action type flags
- wall remaining by relative player
- current tile and whether action follows draw/play/call
- open-hand / pack count summaries
- genbutsu-style opponent-discarded tiles
- self-draw vs response context
- risk flag for BuGang / about-kong situations

Avoid adding by default for Botzone single-core submission:

- expensive online shanten/fan search for every discard candidate
- large runtime ensembles
- features based on hidden information
- flower-tile features unless real game input contains `H1-H8`

## Planner Implications

- Keep force-Hu only through legal mask / calculator-approved Hu; never invent
  Hu outside mask.
- Be conservative with Hu-adjacent rule tweaks because wrong Hu ends the game
  with a large penalty.
- PASS protection after opponent discard is valuable when call margin is weak.
- BuGang and about-kong states deserve explicit context because rob-kong and
  kong timing change risk/reward.
- Since only one winner is allowed on multi-Hu, relative seat after discarder is
  strategically meaningful for both attack and defense.

## Next Experiments

- Add/verify cheap `is_self_draw_context`, `is_response_context`, and
  `about_kong_context` features in a future rich_v2/rich_v3 schema if needed.
- Consider a lightweight student-side planner that only biases PASS/call/play
  within legal mask, and benchmark it under one-CPU constraints.
