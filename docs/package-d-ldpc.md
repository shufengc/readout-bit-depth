# Package D, classical LDPC counterpart

Package D asks the readout bit-depth question on a classical code. A binary LDPC code is sent over BPSK with Gaussian noise, `y = (1 - 2c) + sigma z`, which is the same channel as the syndrome readout of the quantum packages. The decoder is belief propagation. The package measures how many stored bits per sample the decoder needs, decomposes the gap with the quantizer arms of package A, and repeats package B's distance question as a block-length question.

## Code

| Piece | Location | Content |
|---|---|---|
| Code | `experiments/classical_ldpc/codes.py` | Parity-check loading (the HW4 index format, alist, npy), PEG construction of (3,6)-regular codes, GF(2) encoder, girth |
| Channel and quantizers | `experiments/classical_ldpc/channel.py` | BI-AWGN, symmetric threshold quantizers with exact bin LLRs, mutual information and Shannon limits. An independent re-implementation used to cross-check package A and to build LLR variants A's module does not provide |
| Package A's tables | `experiments/classical_ldpc/readout_a.py` | Adapter around `feasibility/readout-bit-depth/readout_quantization.py`, so the experiments use A's `mi`, `us`, `pc`, `ur`, `uc`, `pz` arms unchanged |
| Decoders | `experiments/classical_ldpc/decoders.py` | Batched numpy BP: sum-product, min-sum, normalized min-sum (alpha 0.75), offset min-sum (beta 0.15), early stop on a zero syndrome |
| Sweeps | `experiments/classical_ldpc/sim.py` | BLER against Eb/N0, the Eb/N0 where BLER crosses 1e-2 from a weighted quadratic fit of log BLER, 68 percent interval from a binomial bootstrap |
| Bit depth, LLR calibration, decoders | `experiments/ldpc_bit_depth.py` | E1 stored bits x quantizer, E2 LLR calibration variants, E3 decoder algorithms |
| Paired decomposition | `experiments/ldpc_paired_decomposition.py` | Package A's arms and contrasts on the LDPC code, every arm on the same frames |
| Block-length scan | `experiments/ldpc_length_scan.py` | Ratio to continuous readout against n, and the equivalent SNR loss |
| Surface reading | `experiments/surface_equivalent_noise.py` | Package B's distance slopes converted to an equivalent increase of physical noise |
| Paired check | `experiments/ldpc_paired_check.py` | Small E2 differences re-measured on identical frames |
| Figures | `experiments/ldpc_figures.py` | Seven figures in `results/2026-11-23-ldpc-classical/figures/` |
| Tests | `tests/test_classical_ldpc.py` | 32 checks, about 15 s |

Bits are counted as in package A: an arm named `mi2` has 2 reliability bits and 3 stored bits. Tables in this file give both.

## Agreement with package A

D's MI-optimal and equal-step quantizers were written without A's code. At Eb/N0 = 1.5, 2.5 and 3.5 dB and 2 to 4 stored bits they reproduce A's `mi{b}` and `us{b}`: thresholds agree to 2e-6, bin weights to 7e-6, mutual information exactly. `tests/test_classical_ldpc.py` repeats this comparison. D's own uniform-in-q grid differs from A's `pc` grid, so every reported uniform-q result uses A's `pc`.

## Bit depth

Rate 1/2 HW4 code (600, 300), sum-product BP, 50 iterations, all-zero codeword. Each point runs to 150 block errors or 60000 frames.

| Stored bits | Reliability bits | MI-optimal, Eb/N0 at BLER 1e-2 | Equal step on abs(y) | Uniform q, calibrated | Shannon limit, MI-optimal | Soft gain recovered, MI-optimal |
|---|---|---|---|---|---|---|
| 1 (hard) | 0 | 4.18 dB | 4.18 | 4.18 | 1.77 | 0 % |
| 2 | 1 | 2.86 | 2.83 | 3.26 | 0.59 | 74 % |
| 3 | 2 | 2.49 | 2.51 | 2.69 | 0.29 | 94 % |
| 4 | 3 | 2.38 | 2.40 | 2.47 | 0.21 | about 100 % |
| continuous | | 2.35 to 2.38 | | | 0.19 | 100 % |

Soft gain recovered is (E_hard - E_b) / (E_hard - E_cont) in dB. Continuous readout gave 2.38 dB in the E1 sweep and 2.35 dB in the E2 sweep with a different seed, which sets the sweep-to-sweep noise at about 0.03 dB. Differences smaller than that are judged on paired frames below.

## Paired decomposition

Package A's arms and contrasts, every arm decoding the same 60000 frames. Differences of block error rate in percentage points, 95 percent paired interval. A's surface and repetition rows are copied from `results/member-a/`.

3 stored bits (`b = 2`), LDPC at Eb/N0 = 2.5 dB:

| Contrast | LDPC, BP | Surface d = 7, p = 0.03, matching (A) | Repetition d = 7, exact (A) |
|---|---|---|---|
| Legacy calibration, ur2 vs uc2 | +0.46 [+0.35, +0.56] | +1.85 | +0.37 |
| Full q grid calibration, pz2 vs pc2 | +0.03 [-0.04, +0.10] | +1.38 | +0.21 |
| Domain, pc2 vs us2 | +1.05 [+0.95, +1.15] | +0.50 | +0.10 |
| Level placement, us2 vs mi2 | +0.06 [-0.01, +0.13] | -0.00, not resolved | +0.01, not resolved |
| Residual, mi2 vs continuous | +0.47 [+0.40, +0.54] | +0.17 | +0.03 |

At 2 stored bits (`b = 1`, 2.75 dB) calibration is worth 14.8 points and the domain 5.1 points; `us1` and `mi1` coincide because both have one threshold. The `pg2` arm, which replaces a zero probability by 2.2e-16, gives BLER 0.40 against 0.021 for `pc2`.

Across the three codes:

- Level placement inside abs(y) has no detectable effect.
- The quantization domain matters. A calibrated uniform grid in q is worse than an equal-step grid on abs(y) in all three codes, and most of all under BP.
- Calibration matters most under matching. Under BP, rounded-q weights on the full grid are already close to the calibrated weights.

## LLR calibration and decoders

E2 and E3 use D's own quantizer, because they need LLR variants. Its MI-optimal weights equal A's `mi` weights to 1e-6.

- Sum-product BP needs the LLR scale. Continuous readout loses 0.32 dB with LLRs halved and 0.24 dB with LLRs doubled. A quantized table built for an SNR 2 dB too high loses 0.11 to 0.14 dB; one built for 2 dB too low loses nothing measurable. On paired frames at 2.5 dB the bin-centre LLR and the low-SNR table are within 0.4 standard errors of the exact table.
- Normalized min-sum is insensitive to every variant, within the 0.05 dB sweep noise, because min-sum is invariant to a common LLR scale (tested).
- A quantizer and table designed once at 2.5 dB and used at every Eb/N0 costs nothing measurable.
- Normalized min-sum matches sum-product within 0.04 dB; on paired frames at 2.5 dB with 3 stored bits it is slightly better (z = -2.3). Plain min-sum loses about 0.33 dB with soft input and reaches 6.0 dB with hard input.

## Block length

Package B finds that P_L(arm)/P_L(cont) on the surface code grows with distance, with ln(ratio) linear in d. The LDPC counterpart uses (3,6)-regular codes with n = 150, 300, 600 (HW4), 1200 and 2400; the PEG matrices are in `results/2026-11-23-ldpc-classical/codes/`. A's `mi1` to `mi3` and continuous readout decode the same frames at Eb/N0 = 1.75 and 2.0 dB. Each cell runs to 400 continuous-readout errors or 6e7 decoded bits.

The equivalent SNR loss is ln(ratio) divided by the slope of ln BLER(cont) per dB between the two points.

| Reliability bits | Stored bits | Ratio at 1.75 dB, n = 150 to 2400 | Equivalent SNR loss, n = 300 to 2400 |
|---|---|---|---|
| 1 | 2 | 1.7 to 26 | 0.29 to 0.34 dB |
| 2 | 3 | 1.16 to 2.9 | 0.092 to 0.098 dB |
| 3 | 4 | 1.04 to 1.31 | 0.023 to 0.024 dB |

The ratio grows with block length as it grows with distance on the surface code, while the loss in channel SNR is constant. A longer code has a steeper waterfall, so the same SNR loss becomes a larger error ratio. At n = 150 BLER is above 0.19 at both points and the conversion overstates the loss. At n = 2400 and 2.0 dB only 14 continuous-readout errors were seen inside the bit cap, so that slope is the least certain.

`experiments/surface_equivalent_noise.py` reads B's ratios the same way. Below threshold ln P_L(cont) is close to a + d g(p). If a quantized readout acts as continuous readout at p + dp, B's slope of ln(ratio) per unit d is g'(p) dp. With g'(p) = 30.7 +- 0.9 estimated from B's continuous readout at p = 0.025 and 0.030:

| Readout | Equivalent increase of p, at p = 0.025 / 0.030 |
|---|---|
| hard | +27 % / +19 % |
| 1 reliability bit | +7.9 % / +5.3 % |
| 2 reliability bits | +2.1 % / +1.5 % |
| 3 reliability bits | +0.5 % / +0.3 % |

The reading assumes ln P_L linear in d, which holds only approximately at p = 0.030, so the numbers are an order of magnitude. On both codes each reliability bit removes about three quarters of the remaining noise penalty, and the growth with code size is the code amplifying a fixed per-readout penalty.

## Checks

| Check | Result |
|---|---|
| `pytest -q tests/test_classical_ldpc.py` | 32 passed |
| Shannon limits at rate 1/2 | 0.187 dB soft, 1.772 dB hard |
| All-zero codeword against random codewords, 3 stored bits, 2 dB | Equal within 3.5 standard errors |
| Second code | The E1 sweep on a PEG (600, 300) code with D's own quantizers, `peg600_summary_ebn0_at_1e-2.csv`, agrees with the HW4 run within 0.05 dB for hard, continuous, MI-optimal and equal-step readout. The uniform-q rows differ by up to 0.08 dB because that run used D's q grid, not A's `pc` |
| Proposal feasibility numbers | Hard 4.13, 2 to 4 stored bits 2.79 / 2.43 / 2.34, continuous 2.31 dB; this run 4.18, 2.86 / 2.49 / 2.38, 2.35 to 2.38 dB |

## Reproduction

From the repository root:

```bash
python -m pytest -q tests/test_classical_ldpc.py
python experiments/ldpc_bit_depth.py --backend A                     # about 45 min on 2 cores; resumes from raw/
python experiments/ldpc_paired_decomposition.py --bits 2 --ebn0 2.5  # about 10 min
python experiments/ldpc_paired_decomposition.py --bits 1 --ebn0 2.75
python experiments/ldpc_length_scan.py                                # about 20 min on 2 cores
python experiments/ldpc_paired_check.py
python experiments/surface_equivalent_noise.py                        # needs package B's ratios.csv
python experiments/ldpc_figures.py
```

`ldpc_bit_depth.py` skips every configuration already saved in `raw/`, so with the committed files it only rebuilds the summaries. `ldpc_length_scan.py analyze` rebuilds `length_scan.csv` from `length_scan_raw.csv`. The surface panels of figures 5 and 7 and `surface_equivalent_noise.csv` need `results/2026-11-19-surface-distance-scaling/ratios.csv` from package B.
