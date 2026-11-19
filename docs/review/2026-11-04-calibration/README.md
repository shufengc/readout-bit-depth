# Calibration review

Review of the uniform truncation baseline in `feasibility/readout-bit-depth/`, run on 2026-11-04 before the Project 1 experiments start. The prototype was imported read-only. Every number below was measured on seed streams that no prototype run used, and is stored in this folder.

## Findings

| Finding | Evidence |
|---|---|
| The prototype's uniform grid differs from the released code of arXiv 2411.16228. The prototype rounds q to multiples of 2^-b, which gives 2^(b-1)+1 levels. The released code uses 2^b levels on [0, 1/2] with step 0.5/(2^b - 1). The paper text gives no grid | `source/grids.txt`, `source/fig17_levels.txt`, `source/released-code-fba86b4/convertor.cpp` |
| A truncated q of zero has no rule in the paper text. The released code at commit fba86b4 replaces it with 2.2e-16 on soft edges, weight 36.04. The Python rewrite at the repository head clips to 1e-12, weight 27.63. The prototype holds it at 2^-(b+2), weight 4.14 at b = 4 and 5.54 at b = 6 | `source/released-code-fba86b4/convdecoders.cpp`, `evidence.json` |
| The prototype's rounded-probability weights underweight the bin with most of the mass. At p = 0.03 that bin holds 59 to 96 percent of readouts, and its weight is 1.05 to 2.20 nats below the calibrated value. The released code's zero rule overweights the same bin | `analytic/summary.txt`, `source/grids.txt` |
| Calibration alone removes 38 to 72 percent of the prototype baseline's excess over continuous readout on the surface code at d = 7 | `surface/result_full.json` |
| With calibrated weights on the prototype grid, the 2-bit MI-optimal quantizer matches uniform truncation of q at 5 bits on the surface code at d = 7, and at 4 bits at d = 5 on both codes. On the repetition memory at d = 7, 4 calibrated bits remain 2.6 paired standard errors worse and 6 bits are better. 5 bits were not run there | `surface/extra_b5.log`, `repetition/big.txt` |
| A uniform quantizer of the readout magnitude with all 2^b codes and calibrated weights is at most about one paired standard error worse than the MI-optimal quantizer at 2 and 3 bits. On the repetition memory at d = 5 with 2000000 shots it is better at 2 bits, by 3.3 paired standard errors, although its mutual information is lower | `surface/`, `repetition/big.txt` |
| The saved headline reproduces against the prototype baseline. On 120000 new shots at d = 7, p = 0.03 the 6-bit ratio to continuous is 1.049 and the 2-bit MI-optimal ratio is 1.045 | `surface/result_full.json` |

## Surface code, d = 7, p = 0.03

120000 paired shots, seed `[20261104, 2, 7, c]` for chunks c = 0 to 29. Every arm stores the sign plus b magnitude bits.

| Arm | b | Levels | P_L | Ratio to continuous |
|---|---|---|---|---|
| Continuous | | | 0.0358 | 1 |
| Hard | 0 | 1 | 0.0802 | 2.24 |
| MI-optimal | 2 | 4 | 0.0374 | 1.045 |
| MI-optimal | 3 | 8 | 0.0359 | 1.003 |
| Uniform magnitude, calibrated | 2 | 4 | 0.0377 | 1.053 |
| Uniform magnitude, calibrated | 3 | 8 | 0.0362 | 1.010 |
| Prototype uniform q | 4 | 9 | 0.0428 | 1.194 |
| Prototype uniform q | 6 | 33 | 0.0376 | 1.049 |
| Prototype grid, calibrated | 4 | 9 | 0.0389 | 1.087 |
| Prototype grid, calibrated | 5 | 17 | 0.0377 | 1.053 |
| Prototype grid, calibrated | 6 | 33 | 0.0369 | 1.030 |

On a separate 120000-shot run with seed 4112026, the released procedure gives ratios of 1.435 at 4 bits, 1.069 at 6 bits and 1.013 at 8 bits. The released grid with the midpoint zero rule gives 1.118, 1.032 and 1.006.

## Reading

Most of the saved bit saving comes from three design choices. Uniform truncation of q wastes codes on the prototype grid, and on any grid it spaces levels evenly in probability, which merges all confident readouts into one bin. The rounded probabilities then miscalibrate that bin. Threshold placement by mutual information contributes little once the readout magnitude is quantized with all codes and calibrated weights.

The project result is therefore a decomposition at equal storage into calibration, quantization domain and level placement, each measured on paired shots. `docs/spec-m2-comparison.md` specifies that experiment.

## Files

| Path | Content |
|---|---|
| `evidence.json` | Structured evidence from the calibration review. Script paths are relative to this folder |
| `source/` | Grid and zero-rule analysis of the paper and of commit fba86b4 of its released code, with scripts and outputs. The paper is arXiv 2411.16228, Soft information decoding with superconducting qubits. The scripts keep the absolute paths of the review run |
| `source/released-code-fba86b4/` | `convertor.cpp` and `convdecoders.cpp` from github.com/quantumjim/soft_information_decoding at commit fba86b4, with the repository's MIT license |
| `analytic/` | Levels, mutual information and mismatched rates for every arm, with a Monte Carlo check of the bin probabilities |
| `repetition/` | Paired exact-ML diagnostic on the repetition memory, d = 5 and 7, 200000 and 2000000 shots |
| `surface/` | Paired matching diagnostic on the surface code, d = 5 and 7, 120000 shots, with per-shot failure bits in `fails_full_d5.npz` and `fails_full_d7.npz` |
