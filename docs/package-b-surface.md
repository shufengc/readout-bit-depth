# Package B, surface code

Package B measures how much readout precision a surface-code decoder needs as code distance and noise change. Existing results show that two reliability bits do not meet the same accuracy target at every distance.

## Model

A syndrome is the outcome of a parity check. Its analog readout contains both a sign and information about that sign's reliability. A quantizer groups readout magnitudes into bins. Each bin supplies a weight to the decoder.

The decoder uses minimum-weight matching. Logical error rate is the probability that it returns the wrong logical state after one complete memory experiment.

| Item | Setting |
|---|---|
| Code | Planar surface code, code distance d = 5, 7, 9, 11 |
| Data noise | Independent bit flips, p = 0.025 or 0.030 |
| Readout noise | Gaussian noise, with the hard-readout error probability equal to p |
| Rounds | T = d noisy rounds, one further data-flip layer, then a perfect final syndrome |
| Readouts | Hard, MI-optimal with 1 to 4 reliability bits, continuous |
| Pairing | Every readout uses the same data errors and readout samples within a cell |

One sign bit is stored in addition to the reliability bits. Two reliability bits therefore mean three stored bits and four magnitude bins. MI-optimal thresholds maximize mutual information, which measures how much information the bins retain about the measured bit.

## Accuracy target

Each quantized readout is compared with continuous readout under the same decoder and noise model. The ratio is its logical error rate divided by the continuous-readout logical error rate.

The target allows a relative increase of at most 5 percent. Classification uses a paired 95 percent confidence interval.

| Interval | Classification |
|---|---|
| Upper bound at most 1.05 | Within the target |
| Lower bound above 1.05 | Beyond the target |
| Interval crosses 1.05 | Unresolved |

An unresolved comparison does not establish that the readouts meet the target. These intervals apply to individual comparisons. They give no simultaneous guarantee across the scan.

## Saved results

Two reliability bits meet the target at d = 5. Their status is unresolved at d = 7. They exceed the target at d = 9 and d = 11 under both noise settings.

The table uses the saved paired counts from `results/2026-11-19-surface-distance-scaling/raw.json`. Intervals use the log-ratio method in `experiments/calibrated_readout.py` at commit `799622c`.

| Data-flip probability p | Code distance d | Ratio with paired 95 percent interval | Classification |
|---|---|---|---|
| 0.025 | 5 | 1.0255, 1.0135 to 1.0376 | Within |
| 0.025 | 7 | 1.0579, 1.0440 to 1.0719 | Unresolved |
| 0.025 | 9 | 1.0910, 1.0697 to 1.1128 | Beyond |
| 0.025 | 11 | 1.1345, 1.1046 to 1.1652 | Beyond |
| 0.030 | 5 | 1.0246, 1.0155 to 1.0339 | Within |
| 0.030 | 7 | 1.0504, 1.0380 to 1.0629 | Unresolved |
| 0.030 | 9 | 1.0717, 1.0555 to 1.0881 | Beyond |
| 0.030 | 11 | 1.1249, 1.1027 to 1.1475 | Beyond |

The relative penalty grows with code distance in this scan. Absolute logical error can still decrease because continuous readout improves faster. The result covers this noise model and matching decoder.

Memory duration also grows because T = d. This scan measures distance and duration together.

The earlier summary described a fitted crossing near d = 7. That crossing does not decide whether a measured cell meets the confidence-interval criterion. The table above gives the decision for each measured cell.

## Reproduction

`experiments/surface_distance_scaling.py` generates and summarizes the saved scan. Its CSV now includes paired 95 percent ratio intervals and the target classification. The ratio figures use these intervals. Slope plots retain two-standard-error bars, as labeled.

For quantized failures `ka`, continuous failures `kc`, and the count `x` of shots where their failure indicators differ:

```python
ratio = ka / kc
half_width = 1.959963984540054 * sqrt(x / (ka * kc))
lower = ratio * exp(-half_width)
upper = ratio * exp(half_width)
```

This approximation requires positive failure counts. Sparse or zero-count results need a separate interval method.

```bash
python -m pytest -q tests
RBD_WORKERS=6 python experiments/surface_distance_scaling.py check
python experiments/surface_distance_scaling.py analyze
```

`analyze` regenerates summaries and figures from saved counts. A new simulation uses the `run` command and writes new outputs.

## Remaining work

| Item | Completion evidence |
|---|---|
| Shared quantizers | Package A arms used on identical surface-code shots |
| Calibration | Same bins, changed decoder weights, paired error-rate difference |
| Bin placement | Equal stored bits and calibrated weights for uniform and MI-optimal bins |
| Wider comparison | Code distance d = 5, 7, 9 at p = 0.025, 0.030, 0.035 |
| Reporting | One interval method in code, CSV files, figures and text |

The added data-flip layer must be enabled for every new surface comparison. Results from the earlier round convention remain separate.
