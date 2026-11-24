# Calibrated surface comparison

The final surface grid measures calibration and bin placement at equal storage. This specification replaces the earlier planned grid for Package B. The completed repetition and LDPC experiments retain their recorded protocols.

## Model

Use the shared Gaussian readout implementation and minimum-weight matching. Each memory experiment has T = d noisy rounds, one additional data-flip layer and a perfect final syndrome.

| Quantity | Fixed choice |
|---|---|
| Code distance | d = 5, 7, 9 |
| Data-flip probability | p = 0.025, 0.030, 0.035 |
| Readout noise | Hard-readout error probability equals p |
| Reliability bits | 2 and 3 |
| Samples | 400,000 paired shots per cell |
| Chunks | 100 chunks of 4,000 shots |
| Evaluation seed | Root 20261110, code tag 1, distance, noise index, chunk |
| Pilot seed | Root 20261123, code tag 99, distance, noise index, chunk |

All readouts share the same noise samples within a cell. Bit depths also share those samples. A cell's sample count is unchanged by the number of readouts.

The existing anchor uses the first 120,000 shots of the d = 7, p = 0.030 cell. It is a replay reference within the new sample, not an independent sample to add.

## Readouts

Use hard and continuous readout and the seven shared families at each bit depth.

| Pair | Purpose |
|---|---|
| ur and uc | Legacy bins, weights changed by calibration |
| pz and pc | Full probability grid, weights changed by calibration |
| pc and us | Probability grid against equally spaced magnitude thresholds |
| us and mi | Uniform against MI-optimal magnitude thresholds |
| mi and continuous | Remaining loss after optimized quantization |

The pg family also reports the released zero-probability weight rule. Full grids use all magnitude levels. Legacy grids use fewer levels, so storage bits and active levels are reported separately.

## Decisions

Use paired 95 percent log-ratio intervals against continuous readout. The target is a relative logical error increase of at most 5 percent.

| Interval | Decision |
|---|---|
| Upper end at most 1.05 | Within |
| Lower end above 1.05 | Beyond |
| Interval crosses 1.05 | Unresolved |

Intervals apply to individual comparisons. The smallest passing value is the smallest tested precision in this grid. No claim is made about untested lower precisions.

Report paired failure-rate differences for the calibration and placement comparisons. A difference interval containing zero leaves superiority unresolved. It does not prove equivalence.

## Sampling and outputs

Declare the sample budget before each run. Benchmark the complete arm set before launching the grid. Do not stop a run when it first reaches the target.

Save each chunk under its unique cell and seed. Preserve the environment versions and source hashes. Rebuild tables and figures from saved counts.

| Output | Content |
|---|---|
| manifest.json | Protocol, environment, source hashes and pilot timing |
| chunks/ | Paired failure counts and discordance matrices |
| surface-d*-p*.json | Complete cell summaries |
| arms.csv | Error rates, paired ratio intervals and classifications |
| contrasts.csv | Calibration and placement differences |
| figures/ | Accuracy-target and calibration comparisons |

## Completion

Every declared cell has its full sample budget. The anchor replay agrees in all failure and discordance counts. Combined tests pass, saved results regenerate, and the independent review has no unresolved correctness finding.

Qubit decay and circuit-level noise remain outside this comparison.
