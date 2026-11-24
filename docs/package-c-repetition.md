# Package C, repetition memory

Calibrated soft readout reduces the measured Matching penalty. Quantization still removes information, even when Matching is close to exact decoding.

## Model

The trellis sums probabilities of error histories with the same logical outcome. Correct readout likelihoods make it an exact logical decoder for this model.

| Item | Setting |
|---|---|
| Code distance | d = 5, 7, 9 |
| Data-flip probability | p = 0.06 |
| Gaussian readout noise | sigma = 0.5, 0.6, 0.7 |
| Rounds | T = d noisy rounds, another data-flip layer, then a perfect final syndrome |
| Samples | 200,000 paired shots per cell |
| Precision | One, two or three reliability bits, plus the sign |

Every sample is decoded by the trellis and Matching. Bit-depth runs reuse the same samples. Repeated hard and continuous baselines count once.

## Likelihoods

Hard, continuous, `uc`, `pc`, `us` and `mi` use the correct channel likelihoods for their readout. Their trellis output is the ML reference.

The `ur`, `pg` and `pz` arms use rounded probability weights. Their trellis output uses a mismatched channel model. Matching can outperform these rows without exceeding the true-channel optimum.

The one-bit `us` and `mi` designs have identical bins and weights. Other calibrated designs can have larger decoder penalties.

## Separate losses

Readout loss compares quantized ML with continuous ML. Decoder loss compares Matching with ML at fixed readout. Their sum is the total excess over continuous ML.

All comparisons use paired samples. Total uncertainty includes the covariance between the two loss terms. The saved decomposition applies to calibrated arms.

![Loss decomposition](../results/repetition-calibrated-gap/decomposition.png)

At sigma = 0.6 and d = 9, the hard-readout Matching penalty is about 23 percent relative to hard-readout ML. With `mi1`, this penalty is about 3 percent.

The same `mi1` Matching result still has about 20 percent more logical errors than continuous-readout Matching. A small decoder penalty leaves a separate precision cost.

## Accuracy target

Each quantized readout is compared with continuous readout under the same decoder. The target allows at most 5 percent more logical errors.

Decisions use pointwise paired 95 percent intervals. A crossing interval remains unresolved. Zero observed disagreements alone do not establish equal population error rates.

For MI-optimal three-bit readout, eight of nine settings meet the target under each decoder. The remaining setting is sigma = 0.5 and d = 9.

Uniform magnitude with three reliability bits meets the target in all nine settings under ML. Under Matching, sigma = 0.6 and d = 9 remains unresolved.

These are scoped results. Three reliability bits require four stored bits including the sign.

## Limits

Distance and memory duration increase together. The growing hard-readout ratio measures a relative penalty. Its absolute error-rate difference can decrease across the same settings.

Calibration assumes a known Gaussian channel. The experiment excludes faulty gates and calibration from finite samples. It does not establish a universal precision requirement.

## Saved outputs

Each noise folder contains `arms.csv`, `decomposition.csv`, `contrasts.csv`, `readout-tables.json` and `analysis_manifest.json`.

The readout tables are reconstructed from the shared source during analysis. The manifest records analysis hashes separately from the original sampling metadata. Raw counts remain unchanged.

```bash
python experiments/repetition_calibrated_gap.py analyze --sigma 0.5
python experiments/repetition_calibrated_gap.py analyze --sigma 0.6
python experiments/repetition_calibrated_gap.py analyze --sigma 0.7
python experiments/repetition_calibrated_gap.py compare
python experiments/repetition_calibrated_gap.py replay --workers 6
python -m pytest -q tests
```
