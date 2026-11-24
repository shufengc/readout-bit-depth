# Calibrated surface results

This experiment compares readout precision, calibration and bin placement on the same surface-code memory samples. The protocol is in `docs/spec-m2-comparison.md`.

## Protocol

| Quantity | Value |
|---|---|
| Code distance | 5, 7, 9 |
| Data-flip probability | 0.025, 0.030, 0.035 |
| Reliability bits | 2 and 3, plus one stored sign bit |
| Shots per cell | 400,000 |
| Rounds | T = d noisy rounds, another data-flip layer, then a perfect final syndrome |
| Readouts | Hard, continuous and seven quantizer families at each bit depth |

Every arm uses the same data errors and readout values within a cell. The first 120,000 shots at d = 7 and p = 0.030 reproduce the saved Package A anchor. They are included once in the cell total.

## Files

| File | Content |
|---|---|
| `manifest.json` | Original sampling specification, source hashes and pilot timings |
| `provenance.json` | Published commit containing the recorded sampling source |
| `chunks/` | Failure counts and paired disagreements for each unique seed |
| `surface-d*-p*.json` | Full cell summaries and quantizer definitions |
| `analysis_manifest.json` | Analysis source hashes and validated summary hashes |
| `arms.csv` | Error rates, ratios, intervals and target decisions |
| `contrasts.csv` | Paired calibration and bin-placement differences |
| `summary.json` | Counts of target decisions across cells |
| `figures/` | Readout-target and calibration plots |
| `report_manifest.json` | Exporter source hash and output hashes |

In each paired tally, `n` counts shots and `k[i]` counts failures for arm `i`. Entry `x[i][j]` counts shots where only one of those arms fails. Both statistics are needed to retain covariance.

## Decisions

A readout meets the target when its paired 95 percent ratio interval has an upper bound at most 1.05. A lower bound above 1.05 puts it beyond the target. An interval crossing 1.05 remains unresolved.

Intervals apply to each comparison separately. There is no simultaneous coverage claim across the grid. A bin-placement interval containing zero leaves superiority unresolved and does not establish equivalence.

## Reproduction

Run from the repository root with the pinned environment.

```bash
python experiments/surface_calibrated_grid.py summarize --workers 8
python experiments/report_surface_calibrated_grid.py
```

The sampling files at commit `e28bdca` match every source hash in the original manifest. Later driver changes add input validation and shared interval handling. Summary commands record these analysis changes separately and leave the sampling manifest unchanged.

New simulations use a separate output folder and begin with the `pilot` command listed in the repository README. A resumed simulation requires its original source hashes and environment.
