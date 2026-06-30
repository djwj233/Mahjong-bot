# Release Notes

## Rich V2 Teacher

This release replaces the previous V5 package with the ordinary `rich_v2`
teacher model.

Important constraints:

- Keep the Botzone keep-running marker:
  `>>>BOTZONE_REQUEST_KEEP_RUNNING<<<`.
- Keep hard legal-action masking in the model forward pass.
- Use `release/botzone_rich_v2_teacher.zip` as the code upload archive.
- Use `/data/rich_v2_teacher/rich_v2_teacher.pt` as the preferred checkpoint
  location on Botzone.
- Keep the runtime single-model, no-planner, and no-ensemble unless a later
  evaluation proves the added CPU risk is worth it.

## Known Tradeoffs

`rich_v2` is stronger in local mixed-table checks than V5 and V6-planner
baselines, but it is heavier on single-core CPU. Online practice and rating
results can have high variance, so local multi-seed evaluations, illegal-action
counts, startup smoke checks, and protocol compatibility should all be reviewed
before release.

The PDF research report is intentionally not tracked in this repository to keep
the public version anonymous.
