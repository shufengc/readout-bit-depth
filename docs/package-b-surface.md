# Package B, surface code with matching

Package B measures how the logical error rate of the surface code depends on the number of reliability bits per readout, the noise level and the code distance. This file describes the code, the distance scan of 2026-11-19 and the numbers other packages can take from it.

## Code

| Piece | Location | Content |
|---|---|---|
| Code and noise | `common.planar_code`, `common.sample` in `feasibility/readout-bit-depth/` | Planar surface code of distance d with phenomenological bit flips and Gaussian readout `y = (1 - 2s) + sigma z` |
| Decoder | `common.matching_fixed`, `common.matching_per_shot` | Minimum-weight matching with PyMatching. Hard readout uses one fixed graph. Every other readout rebuilds the graph for each shot with that shot's measurement weights |
| Quantizers | `common.quantizer(sigma, bits)` | MI-optimal bin edges on `abs(y)` and the calibrated weight of each bin |
| Threshold and bit sweep | `feasibility/readout-bit-depth/surface.py` | The 2026-11-02 prototype run: hard-readout threshold and logical error against readout bits at d = 3 to 9 |
| Distance scan | `experiments/surface_distance_scaling.py` | The run described below |
| Tests | `tests/test_surface_distance_scaling.py` | A chunk is deterministic under its seed, and the hard arm equals a direct decode of the same seed stream |

`decode_chunk(seed, d, shots, p, arms)` in the scan script is the entry point for a new experiment. It samples one chunk and returns the paired failure tally of every arm on the same shots.

## Distance scan

Question: does the penalty of a quantized readout grow with code distance on the surface code with matching, as it does on the repetition memory with exact decoding?

| Item | Setting |
|---|---|
| Round convention | `RBD_FINAL_FLIP=1`: T = d noisy rounds, d + 1 flip layers, perfect final round |
| Noise | p = 0.025 and p = 0.030, with `sigma = sigma_for_flip(p)` |
| Distance | 5, 7, 9, 11 |
| Readouts | hard, MI-optimal with 1 to 4 reliability bits, continuous. All decode the same shots |
| Shots | 200000 to 480000 per cell at p = 0.025, 200000 per cell at p = 0.030 |
| Seeds | Root 20261121, chunk c of a cell seeded with `[20261121, 1, d, setting, c]` |

Logical error rate relative to continuous readout, with one standard error of the paired ratio:

| p | d | hard | 1 bit | 2 bits | 3 bits | 4 bits |
|---|---|---|---|---|---|---|
| 0.025 | 5 | 1.677 ± 0.017 | 1.077 ± 0.008 | 1.026 ± 0.006 | 1.007 ± 0.003 | 1.001 ± 0.003 |
| 0.025 | 7 | 2.509 ± 0.027 | 1.209 ± 0.010 | 1.058 ± 0.007 | 1.008 ± 0.004 | 1.004 ± 0.003 |
| 0.025 | 9 | 3.720 ± 0.059 | 1.354 ± 0.018 | 1.091 ± 0.011 | 1.023 ± 0.007 | 1.006 ± 0.005 |
| 0.025 | 11 | 6.074 ± 0.128 | 1.571 ± 0.029 | 1.135 ± 0.016 | 1.034 ± 0.010 | 1.022 ± 0.007 |
| 0.030 | 5 | 1.627 ± 0.013 | 1.093 ± 0.006 | 1.025 ± 0.005 | 1.006 ± 0.003 | 1.007 ± 0.002 |
| 0.030 | 7 | 2.242 ± 0.023 | 1.185 ± 0.009 | 1.050 ± 0.006 | 1.006 ± 0.004 | 1.000 ± 0.003 |
| 0.030 | 9 | 3.197 ± 0.041 | 1.306 ± 0.014 | 1.072 ± 0.008 | 1.019 ± 0.006 | 1.008 ± 0.004 |
| 0.030 | 11 | 4.597 ± 0.072 | 1.496 ± 0.020 | 1.125 ± 0.011 | 1.022 ± 0.007 | 1.010 ± 0.005 |

Slope of ln(ratio) per unit of d, from a weighted linear fit:

| Readout | Surface, p = 0.025 | Surface, p = 0.030 | Repetition, p = 0.06, exact decoding |
|---|---|---|---|
| hard | 0.2085 ± 0.0033 | 0.1715 ± 0.0025 | 0.0857 |
| 1 bit | 0.0603 ± 0.0026 | 0.0491 ± 0.0020 | 0.0300 |
| 2 bits | 0.0163 ± 0.0021 | 0.0139 ± 0.0016 | 0.0079 |
| 3 bits | 0.0038 ± 0.0013 | 0.0025 ± 0.0011 | 0.0016 |
| 4 bits | 0.0024 ± 0.0010 | 0.0003 ± 0.0008 | Not run |

## Findings

- The penalty grows with distance for hard readout, 1 bit and 2 bits. The 2-bit slope is 8 standard errors from zero at p = 0.025 and 9 at p = 0.030.
- Two reliability bits pass 5 percent above continuous readout near d = 7. The fitted line crosses at d = 6.5 for p = 0.025 and at d = 6.9 for p = 0.030, and at d = 9 and d = 11 the ratio is beyond 5 percent in both settings. On the repetition memory the same line is passed near d = 9.
- Each added bit divides the slope by 3.5 to 5.5 from hard readout to 3 bits, the same range as on the repetition memory.
- Growth at 3 bits is marginal, 3.0 and 2.4 standard errors. Growth at 4 bits is unresolved.
- The surface code slopes are about twice the repetition slopes. The two runs differ in code, decoder, noise level and sigma, so this is an observation and no more.
- p = 0.030 sits at the hard-readout threshold, where the hard logical error rate is nearly flat in d. The hard ratio grows there because continuous readout keeps improving.

## Checks

| Check | Result |
|---|---|
| `pytest -q tests` | 17 passed |
| d = 7, p = 0.030, 40000 fresh shots against the saved final-flip run | hard, 2 bits and continuous within 1.5 standard errors |
| Replay of the saved run's seed stream through the scan script | Every failure count identical |
| Cross-check against the saved final-flip run, independent shots | 0 of 27 comparisons beyond 2 standard errors at p = 0.030, and 9 of 27 at p = 0.025. The nine sit in the two saved cells of 40000 shots. The replay shows both pipelines agree shot for shot, so the difference is sampling noise in those cells |

## Numbers for the other packages

`results/2026-11-19-surface-distance-scaling/ratios.csv` holds one row per setting, distance and readout: the logical error rate, its standard error, and the ratio to continuous readout with its error. A plot that puts the LDPC code or the repetition memory beside the surface code reads the column `ratio_to_cont` against `reliability_bits`.

## Reproduction

From the repository root, with the environment of the README:

```bash
python -m pytest -q tests
RBD_WORKERS=6 python experiments/surface_distance_scaling.py check
RBD_WORKERS=6 python experiments/surface_distance_scaling.py run
python experiments/surface_distance_scaling.py analyze
```

The run takes about 30 minutes on 6 workers. `analyze` rebuilds `summary.txt`, `summary.json`, `ratios.csv` and `figure.png` from the saved counts in `raw.json`.

## Next

| Step | Content |
|---|---|
| Sources of the gap | Surface code at d = 5, 7, 9 and three noise levels with the quantizer arms of package A: calibration, quantization domain and bin placement at an equal number of stored bits |
| Tighter d = 11 | More shots at d = 11 for 3 and 4 bits, where the growth is unresolved |
| Figures | Logical error against reliability bits per distance, and the penalty against distance |
