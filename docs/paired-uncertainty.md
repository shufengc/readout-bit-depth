# Paired uncertainty

A ratio compares two measured error rates. Its uncertainty includes both rates and their correlation on the same samples.

## Ratio

Let `ka` be quantized-readout failures, `kc` continuous-readout failures, and `x` samples on which only one method fails.

```text
ratio = ka / kc
log_ratio_variance = x / (ka * kc)
ratio_standard_error = ratio * sqrt(log_ratio_variance)
ratio_95_interval = ratio * exp(plus_or_minus 1.96 * sqrt(log_ratio_variance))
```

These are large-sample paired estimates. A zero failure count or zero observed disagreements leaves the interval unresolved. An arm compared with itself has ratio one by definition. The interval applies to one comparison, with no adjustment across the experiment grid.

The earlier LDPC length scan divided a difference standard error by the continuous-readout rate. That calculation held the ratio denominator fixed. In the largest-ratio example, the corrected standard error is about ten times the saved value.

## Saved counts

`length_scan_raw_legacy.csv` preserves the original file. Its difference standard error and failure totals identify the integer count `x`. The recovery checks rounding, parity and every cell of the paired outcome table.

The corrected `length_scan_raw.csv` stores failures unique to each readout and failures shared by both. Its `pair_counts_source` column identifies recovered counts. New simulations save these counts directly. Recovery changes no observed failure total and uses no new simulated sample.

## SNR conversion

The equivalent SNR loss divides a weighted log error ratio by the slope of the continuous-readout error curve. That slope also comes from sampled data.

The bootstrap resamples the paired outcome table at each SNR. Each draw recomputes both ratios, their weights and the continuous-readout slope. This retains the shared reference fluctuations in the converted loss.

The bootstrap uses 10,000 draws with fixed seeds. It reports a standard error, a percentile 95 percent interval and the fraction of valid draws. If fewer than 99 percent are valid, the loss interval remains unresolved.

These approximate intervals condition on the observed sample sizes. The original length scan stopped at a reference-error target or a bit budget. Each corrected row records its stopping reason. The bootstrap does not replay that stopping rule. Sparse reference errors and the two-point slope approximation remain limits of the SNR interpretation.

The surface equivalent-noise calculation also refits both slopes in a paired bootstrap. Its ratio slope and continuous-readout slope share reference failures. This covariance is retained. The conversion remains an exploratory linear approximation using two noise settings.

## Validation

Tests compare the ratio formula with the joint-outcome covariance and a multinomial simulation. They also check the saved large-ratio example, exact legacy-count recovery and the SNR bootstrap.

```bash
python -m pytest -q tests/test_paired_uncertainty.py
python experiments/ldpc_length_scan.py analyze
```
