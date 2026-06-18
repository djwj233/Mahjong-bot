# Release Notes

## V5

V5 is based on the rich_v1 supervised policy. It is the stable recommended release because it is small, mask-first, compatible with the Botzone protocol, and less memory-risky than later larger experiments.

Important constraints:

- Keep the four-file Botzone protocol format aligned with `docs/botzone_v3_reference.zip`.
- Keep the `>>>BOTZONE_REQUEST_KEEP_RUNNING<<<` marker.
- Do not remove the legal action mask.
- Prefer `/data/v5/v5_best.pkl` for the checkpoint path.

## Later Experiments

V6/V6-planner were explored after V5. They improved against V3/V4 but did not reliably beat V5 head-to-head and used more memory. They are intentionally not included in this GitHub V5 release folder.
