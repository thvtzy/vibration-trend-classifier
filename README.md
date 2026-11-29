# Vibration Trend Classification and Onset Estimation

A zero-dependency Python 3 program (standard library only) that classifies
industrial vibration trend series and estimates when a confirmed change
began.

For every `.in` file in `MAKEFUN_INPUT_DIR` (one JSON object with
`timestamps` and `values` arrays) it writes a matching `.out` file to
`MAKEFUN_OUTPUT_DIR` with one JSON line: `{"label": ..., "onset_time": ...}`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

## Approach

- Work in log10 space, where multiplicative sensor noise is additive.
- Separate inactive floor readings (largest gap in the sorted level
  distribution, guarded so a genuine low era is never split off) and mark
  isolated glitches against a tight local neighbourhood.
- Fit three change shapes by exact segment least squares on prefix sums:
  a step (constant/constant), a rise (flat then a rising line, i.e. a
  hinge), and a spike (constant/elevated/constant, seeded from step
  splits and smoothed-path level crossings). Candidates must clear an
  F-style significance gate and median-based effect-size checks.
- Onset refinement follows the task definition — when the baseline first
  departs: a walk-back over the ramp for steps; for rises, the best
  fitting of three power hinges (exponents 0.5 / 1 / 2 for decelerating,
  linear and accelerating climbs, fitted on an index-binned copy), with
  a guard that keeps a flat pre-onset regime plateau from pulling the
  onset early.
- An elevation that starts at its peak right after an inactive gap and
  decays back is a restart transient (a temporary effect), not a spike.
- The brief's confirmation counts (readings and spans before/after the
  onset, spike elevation plus recovery) decide between a confirmed label
  and `insufficient_data`; a short elevated tail at the very end and the
  ambiguous confirmation zone also map to `insufficient_data`.
- Fully deterministic: no randomness, no wall-clock or environment
  dependence; repeated runs write identical bytes.

Run it with:

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```
