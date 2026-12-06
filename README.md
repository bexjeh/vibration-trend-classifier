# vibration-trend-classifier

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/bexjeh/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/bexjeh/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify a vibration series and estimate when its baseline changed: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, with an onset time for a confirmed change. Python 3.13 standard library only; deterministic; O(n log n).

## Run it

```sh
python3 main.py
```

Reads one JSON line `{"timestamps": [...], "values": [...]}` from each `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line `{"label": ..., "onset_time": ...}` to the matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`).

## Method

All levels are worked in log10 amplitude, where multiplicative changes are additive and heavy-tailed noise stays tame:

1. Drop the inactive floor: the sensor logs a very low floor level while the machine is off. The floor is the lowest cluster of log-values, split off at the biggest gap in the lower part of the sorted values, when the low cluster looks like a floor (tiny raw median, small fraction of the next level, or time-interleaved with much higher readings across a wide gap).
2. Rules A/B on the remaining active readings (glitches kept as timestamps): fewer than 15 active readings, or an active span under 14 days, means `insufficient_data` regardless of shape.
3. Remove isolated glitches: a reading far from the median of its four nearest neighbours while those neighbours agree with each other.
4. Change-point scan with prefix sums: the split maximising (post mean − pre mean) in log space, requiring at least 6 pre readings spanning 10 days and 7 post readings spanning 14 days. A candidate is confirmed only when the median of the first post readings sits clearly above the early baseline (the level the pre-split readings spend most time at).
5. Onset is found by walking back from the split while the local median stays above the baseline, and is reported as the midpoint of the two readings bracketing the departure. For a continuing rise the onset is refined from the rise shape: a quadratic fit whose vertex is the onset for an accelerating rise, extrapolated back to the baseline for a near-linear rise; a saturating rise is not refined, since the walk-back is already accurate there.
6. Shape: a post-onset peak (3-reading medians) that then falls most of the way back to the baseline is a `spike_recovery`, with its onset re-derived from where the elevation starts; a level that keeps climbing through the end is a `sustained_rise`; a later post region that holds both the old level and the new level is a reshuffle of the old operating levels, not a change; otherwise the new level is a `step_stable`.
7. Rule C: with A/B satisfied, an upward departure confined to the last 2–5 readings, within 7 days of the last active reading, and not a decaying restart transient or a return to an earlier high level, means `insufficient_data`. Anything else with no confirmed change is `no_change`.

## Validation

- Dev examples: 8/8 with the kit's reference checker.
- Synthetic cases generated per the brief's generative description (rise / step / spike / no-change / insufficient A–B–C, with gaps, glitches, transients, cycles, two-level alternation, inactive floor periods), each seeded independently: 26/26 on the primary set and 25/26 on a second seed set. The one remaining miss is a data-limited instance: a slow piecewise rise whose early phase has only three readings, all at or below the baseline from noise, so no detector can see the departure before it appears.
- Performance: 30,000 points in ~0.3 s (limit 1.2 s per case); two runs write identical bytes.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
