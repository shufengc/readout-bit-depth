# Package B, surface code

Two reliability bits do not meet the 5 percent accuracy target across the tested surface-code settings. Calibrating the decoder weights reduces logical error with the bins held fixed.

## Model

A syndrome is the outcome of a parity check. Its analog readout contains a sign and information about that sign's reliability. A quantizer groups readout magnitudes into bins and supplies a weight for each bin.

Minimum-weight matching decodes the resulting checks. Logical error rate is the probability that it returns the wrong logical state after one complete memory experiment.

| Item | Setting |
|---|---|
| Code distance | d = 5, 7, 9 |
| Data-flip probability | p = 0.025, 0.030, 0.035 |
| Readout noise | Gaussian, with hard-readout error probability equal to p |
| Rounds | T = d noisy rounds, another data-flip layer, then a perfect final syndrome |
| Samples | 400,000 paired shots per cell |
| Precision | Two or three reliability bits, plus the sign bit |

All arms use the same noise samples within a cell. The uniform-magnitude design optimizes one spacing between thresholds. The MI-optimal design adjusts individual thresholds to maximize mutual information. Both use all available magnitude bins and calibrated weights.

## Accuracy target

The target allows a logical error rate at most 5 percent above continuous readout under the same decoder. Decisions use a paired 95 percent interval for their error-rate ratio.

An upper bound at most 1.05 gives within. A lower bound above 1.05 gives beyond. An interval crossing 1.05 leaves the decision unresolved.

This target measures readout loss under Matching. The repetition experiment separately measures decoder loss by comparing Matching with ML at fixed readout.

The table gives the decision for two reliability bits.

| Code distance | Data-flip probability | Uniform magnitude | MI-optimal |
|---|---|---|---|
| 5 | 0.025 | Within | Within |
| 5 | 0.030 | Within | Within |
| 5 | 0.035 | Within | Within |
| 7 | 0.025 | Beyond | Beyond |
| 7 | 0.030 | Unresolved | Unresolved |
| 7 | 0.035 | Within | Within |
| 9 | 0.025 | Beyond | Beyond |
| 9 | 0.030 | Beyond | Beyond |
| 9 | 0.035 | Beyond | Beyond |

Three reliability bits meet the target for both designs in all 9 completed cells.

![Readout accuracy target](../results/2026-11-23-surface-calibrated/figures/readout-target.png)

Ratios compare each readout with continuous readout on the same shots. Bars are paired 95 percent intervals. These are individual comparisons, with no simultaneous coverage claim across the grid.

## Calibration

At d = 7 and p = 0.030, calibrating the legacy bins lowers logical error by about two percentage points. The partition stays fixed. A second control changes weights on the full probability grid while retaining all its bins.

![Calibration with fixed bins](../results/2026-11-23-surface-calibrated/figures/calibration.png)

The figure uses two reliability bits and paired 95 percent difference intervals. Both comparisons isolate the effect of decoder weights.

## Bin placement

Uniform magnitude and MI-optimal thresholds give similar logical error rates after calibration. Pointwise comparisons do not identify a consistent winner across the tested settings. Their measured differences are smaller than the calibration effects.

Maximizing mutual information does not directly minimize a code's logical error rate. The placement comparison therefore remains a measured result for each code, noise setting and decoder.

## Limits

Memory duration increases with distance because T = d. Calibration uses the known simulated channel. The study excludes estimated calibration weights, faulty gates and hardware readout dynamics.

The earlier MI-only scan reaches d = 11. Two reliability bits exceed the target at both tested noise levels. Three bits remain unresolved at p = 0.025. The new grid does not establish a universal bit requirement.

The first 120,000 shots of the new d = 7, p = 0.030 cell reproduce the Package A anchor exactly. They are a subset of the cell total.

## Reproduction

The saved [arm table](../results/2026-11-23-surface-calibrated/arms.csv) contains rates, intervals and decisions. The [contrast table](../results/2026-11-23-surface-calibrated/contrasts.csv) retains all calibration and placement differences.

```bash
python experiments/surface_calibrated_grid.py summarize --workers 8
python experiments/report_surface_calibrated_grid.py
python experiments/surface_distance_scaling.py analyze
```

The [result record](../results/2026-11-23-surface-calibrated/README.md) describes the seeds, source hashes and validation. The earlier d = 11 results remain in `results/2026-11-19-surface-distance-scaling/ratios.csv`.
