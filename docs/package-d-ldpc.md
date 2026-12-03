# Package D, classical LDPC

Package D measures the readout precision needed by a classical LDPC decoder. It also tests whether calibration and bin placement explain the loss from quantization.

## Model

The main code has 600 bits and rate one half. It uses the HW4 parity-check matrix over a binary-input Gaussian channel. Belief propagation decodes the received values through repeated updates on the code graph.

One sign bit is stored with the reliability bits. The main bit-depth experiment and paired decomposition use Package A's shared readout tables.

An independent implementation checks the shared quantizer thresholds and decoder weights. These comparisons are included in `tests/test_classical_ldpc.py`.

| Comparison | Measurement |
|---|---|
| Readout precision | Eb/N0 needed for a block error rate of 0.01 |
| Calibration | Failure-rate difference with bins fixed and weights changed |
| Bin placement | Failure-rate difference at equal stored bits and calibrated weights |
| Block length | Error ratio to continuous readout and an approximate equivalent SNR loss |

## Results

Two reliability bits recover about 94 percent of the hard-to-continuous SNR gain on the HW4 code. This means three stored bits including the sign.

The paired decomposition separates changes to the weights from changes to the bins. At two reliability bits, the largest measured LDPC effect comes from changing the quantization domain and its scale. The difference between calibrated uniform-magnitude bins and MI-optimal bins remains unresolved.

The cross-system decomposition figure uses the completed surface grid and the new repetition run. Both memory panels include the final data-flip layer.

The repetition panel uses trellis inference. Its calibrated arms use exact ML, while rounded-weight controls use mismatched likelihoods. Differences between panels also change the code, decoder and noise setting.

Positive values mean fewer errors for the right-hand arm in each comparison. Individual threshold placement remains unresolved in the repetition and LDPC panels. The selected surface setting resolves a small advantage for uniform magnitude.

![Readout contrasts across systems](../results/2026-11-23-ldpc-classical/figures/fig6_decomposition.png)

Each contrast uses paired 95 percent intervals within its own system. Source paths, hashes and plotted values are saved in `figure6-inputs.json`.

The relative LDPC penalty grows across the tested block lengths. After correcting ratio uncertainty, the estimated two-reliability-bit SNR loss remains about 0.09 dB for lengths 300 through 2400. This observation does not establish a constant loss for all lengths.

## Interpretation

A fixed small SNR shift produces a larger error-rate ratio when the reference error curve becomes steeper. This gives one explanation for the length trend. The present fits leave the mechanism unresolved.

The surface conversion maps readout loss to a change in the joint noise parameter p. That parameter controls both data flips and readout noise. Quantization changes the readout representation. The mapped shift is an effective parameter of the approximate model.

## Statistical correction

The original length-scan formula understated ratio uncertainty by holding the reference error rate fixed. The correction uses paired covariance. The SNR-loss interval now jointly resamples the ratios, their weights and the reference slope.

Original raw values remain in `length_scan_raw_legacy.csv`. The corrected raw table includes paired counts and the stopping reason. The method and regression checks are in `docs/paired-uncertainty.md`.

These are approximate intervals at the observed sample size. The original scan stopped at an error target or a bit cap. Its bootstrap does not replay that stopping rule.

## Limits

The broad SNR sweeps use independent samples for different configurations. The decomposition and length scans use paired samples. A universal pairing claim would be incorrect.

Each block length uses one code matrix. The length scan therefore combines length and matrix effects. The largest code also has few continuous-readout failures at the higher SNR.

The SNR conversion uses a slope between two channel settings. It is a local approximation. The surface equivalent-noise calculation is also exploratory and does not establish a shared mechanism across code families.

## Reproduction

Rebuild tables and figures from the saved data without launching new decoder simulations:

```bash
python experiments/ldpc_bit_depth.py --backend A --analyze-only
python experiments/ldpc_length_scan.py analyze
python experiments/surface_equivalent_noise.py
python experiments/ldpc_figures.py
python -m pytest -q tests/test_classical_ldpc.py tests/test_paired_uncertainty.py
```

The decomposition figure reads the completed surface anchor `results/2026-11-23-surface-calibrated/surface-d7-p030.json`, the final-flip repetition counts, and the saved LDPC paired counts. The readout-gain and code-size figures still read `results/2026-11-19-surface-distance-scaling/ratios.csv`. The environment includes pandas from `requirements.txt`.

New simulations use the following commands and write to the result directory. Preserve a saved result set before replacing it.

```bash
python experiments/ldpc_bit_depth.py --backend A --workers 2
python experiments/ldpc_paired_decomposition.py --bits 2 --ebn0 2.5
python experiments/ldpc_paired_decomposition.py --bits 1 --ebn0 2.75
python experiments/ldpc_length_scan.py
```
