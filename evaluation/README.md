# Evaluation Scripts

These scripts are kept as experiment provenance for the reported `rich_v2`
checks.

The Botzone submission runtime does not import this directory. Some mixed-table
scripts depend on the broader local experiment workspace, including old baseline
checkpoints and helper modules such as `policy.py`, `botzone_v3.py`, or an
`RL/env.py` environment wrapper. The self-contained artifact for submission is
`release/botzone_rich_v2_teacher.zip` plus `model/rich_v2_teacher.pt`.
