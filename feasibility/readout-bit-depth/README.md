# Readout bit depth

Feasibility test for the readout bit depth project. It measures logical error against the number of bits used to read each analog syndrome value, on three systems: the planar surface code with matching, the repetition-code memory with an exact trellis ML decoder next to matching, and the hw4 LDPC code with BP over a quantized BI-AWGN channel. The quantizer maximizes the mutual information of the readout channel. On the same shots it is compared with uniform truncation of the soft flip probability, the scheme of the closest published work. Measured on 2026-11-02. One run takes about ten minutes on 11 workers with fixed seeds while other jobs share the machine, and all 84 self-checks pass.

The pipeline reproduces the published phenomenological MWPM threshold. Hard-readout curves for d = 9 and d = 11 cross at p = 0.0294, against 0.0293 in the literature. Two reliability bits plus the sign make the 3-bit ADC of the classical soft-decision rule. On the surface code they recover between 92 and 98 percent of the hard-to-continuous gain at every distance, p and metric measured here. With exact ML on the repetition memory they recover 94 to 97 percent, and on the hw4 code they recover 93.5 percent of the gain in dB. The 1-bit share depends on the metric. At d = 7 and p = 0.03 it is 0.83 in linear P_L, 0.77 in log P_L and 0.78 as a share of the shift in ln p at fixed P_L, against 0.735 in dB on the hw4 code.

Uniform truncation needs three to four more bits for the same logical error. On the surface code at d = 7 and p = 0.03, uniform truncation to 6 bits gives 1.048 times the continuous P_L, level with the MI-optimal 2-bit quantizer at 1.054. Uniform 4 bits are level with the MI-optimal 1 bit, and uniform 1 bit is worse than hard readout.

On the repetition memory, matching is 20 percent worse than exact ML with hard readout and 2 percent worse once one reliability bit is given.

## Prior work

Soft information decoding with superconducting qubits, arXiv 2411.16228, published in APS Open Science 2026, is the closest work. In Sec. III D and App. G it rounds the soft flip probability uniformly to b bits for b = 1 to 15 and plots P_L at b bits over P_L at 64 bits. The codes are repetition codes up to d = 33 decoded by matching in PyMatching, in simulation and on IBM Sherbrooke data. The ratio reaches 1 at 6 bits in simulation and at about 8 bits on hardware, and the abstract states that one byte per measurement suffices. App. G suggests that adaptive truncation could need fewer bits and does not test it. The question of how many readout bits a matching decoder needs has therefore been asked and answered for uniform truncation on repetition codes.

- arXiv 2504.03504, QST 2026, fixes the readout posterior at 8 bits and calls that depth sufficient, with no sweep.
- arXiv 2107.13589, 2021, uses the soft phenomenological model of this test, with the data flip rate equal to p and sigma set so the hard flip rate is p. It runs 32-bit edge weights and expects finite precision to suffice without measuring it. Its Table 1 gives union-find thresholds of 3.665 percent with soft readout and 2.637 percent with hard readout.
- arXiv 2403.00706, PRApplied 22, 044031, 2024, reports up to 6.8 percent lower logical error from soft readout on a d = 3 device, with no bit sweep.
- arXiv 2205.02341, 2022, and a 2023 EPJ Quantum Technology paper from the same group build fixed-point soft-syndrome min-sum decoders for QLDPC codes. Their bit widths are those of decoder messages, and the readout quantizer stays fixed.
- The quantized BI-AWGN limits and the 3-bit soft-decision rule on the classical side are textbook results.

What remains open is a quantizer designed for the readout channel at 1 to 3 bits measured against uniform truncation, the surface-code threshold as a function of readout bits, the exact-ML split of quantization loss from matching loss, and MI-optimal against logical-optimal thresholds under T1 readout.

## Files

| File | Content |
|---|---|
| `run.sh` | Runs every step with the project interpreter in isolated mode and writes the three result files |
| `common.py` | Readout and noise model, MI-optimal quantizer, uniform truncation baseline, planar and repetition codes, space-time matching graph, trellis ML, brute-force ML, paired statistics, pattern bootstrap and JSON input and output |
| `surface.py` | Surface code: hard-readout threshold sweep, readout bit sweep, uniform truncation at d = 7 |
| `repetition.py` | Repetition memory: exact ML against matching for every bit depth, uniform truncation at d = 7, and the 1-bit threshold sweep |
| `classical.py` | Quantized-channel Shannon limits, hw4 BP-100 block error rates per bit depth, dB shares with a joint bootstrap, BP-16 cross-check against hw4 |
| `selfcheck.py` | Construction invariants and reference numbers, one PASS or FAIL line per check |
| `report.py` | Merges the step outputs, computes the share metrics, writes `results.txt`, `results.json` and `figure.png` |
| `parity-check.csv` | hw4 parity-check matrix, copied unchanged from `homeworks/hw4` |
| `out/` | Per-step JSON files, `checks.json` and `run.log` |
| `results.txt`, `results.json` | Every measured number with its standard error, and the check list |
| `figure.png` | Threshold crossing, logical error against bit depth, share of the soft gain recovered, MI-optimal quantizer against uniform truncation |

## Method

Noise follows the phenomenological bit-flip model. Before each of T = d noisy syndrome rounds every data qubit flips with probability p. A perfect final round reads the syndrome of the final data state, and the logical observable is computed from that final data state. No flip layer sits between the last noisy round and the final round, so the last noisy readout carries no information. Each experiment therefore has d flip layers and d - 1 informative noisy rounds, and every P_L here is a rate per memory experiment. This convention gives the same decoding problem as the exploratory repetition script, which used T flip layers with T - 1 noisy rounds.

Each syndrome bit s is read as `y = (1 - 2s) + sigma * z` with standard normal z. On the surface code `sigma = 1/Q^-1(p)`, so the hard flip probability `Q(1/sigma)` equals p. On the repetition memory sigma is 0.6, which gives a hard flip probability of 0.0478 next to a data flip probability of 0.06.

A readout with b reliability bits keeps the sign and puts `|y|` into one of `2^b` bins. The bin thresholds maximize the mutual information of the binary-input quantized channel, found by Nelder-Mead from three starting points. Each bin carries the LLR `log P(bin | correct) / P(bin | flipped)`. The continuous readout uses `2|y|/sigma^2`.

The uniform truncation baseline follows App. G of arXiv 2411.16228. The soft flip probability `q = 1/(1 + exp(|L|))` of the continuous LLR is rounded to the nearest multiple of `2^-b`, and the decoder uses `log((1 - q_b)/q_b)` as the weight. The paper does not say how a value that rounds to zero is handled. Here it is held at `2^-(b+2)`, the midpoint of the zero bin, so every weight stays finite. Since q never exceeds 1/2, b bits give at most `2^(b-1) + 1` levels. The sign is sent as well, so b counts reliability bits as for the MI-optimal quantizer.

The planar code is the hypergraph product of two length-d repetition codes, with `HZ = [h x I, I x h^T]` and `HX = [I x h, h^T x I]`. The Z logical is taken from `ker(HX)` outside `rowspace(HZ)`. The space-time graph has one detector per check and round plus the final round. Data edges weigh `log((1-p)/p)` and each measurement edge takes the per-shot LLR, so PyMatching is rebuilt for every shot. Hard readout uses one fixed graph and batch decoding. The bit sweep covers d = 3, 5, 7 and 9 at p = 0.025, 0.03 and 0.035, with 120,000 shots at p = 0.03 for d up to 7 and at d = 7, p = 0.025, and 40,000 shots elsewhere.

Exact ML on the repetition memory is a forward recursion over the `2^d` data states. Each round applies d butterfly passes for the data flips, then multiplies by `exp(sum_c L_c/2 * (1 - 2 s_c))`, which is the readout likelihood for any per-measurement LLR table. The perfect final syndrome leaves two states, and the decoder picks the likelier one. Matching runs on the same shots with the same LLRs. With uniform truncation the recursion treats `q_b` as exact, so it is ML only for that mismatched channel.

The classical part sends the all-zero hw4 codeword over BI-AWGN at rate 1/2, quantizes each output with the same quantizer, and decodes with `ldpc.BpDecoder`, product-sum, 100 iterations. All bit depths at one Eb/N0 decode the same noise samples. The Eb/N0 for block error rate `1e-2` comes from log-linear interpolation between grid points 0.25 dB apart. The Shannon limit per bit depth is the Eb/N0 where the quantized mutual information equals 1/2.

Every shot is decoded in every readout mode, so comparisons between modes are paired. Standard errors of paired differences use the discordant counts. Four share metrics compare b bits with the hard and continuous readouts:

| Metric | Formula | Standard error |
|---|---|---|
| Linear P_L | `(P_hard - P_b)/(P_hard - P_cont)` | Delta method on paired counts |
| Log P_L | `(ln P_hard - ln P_b)/(ln P_hard - ln P_cont)` | Delta method on paired counts |
| Shift in ln p at fixed P_L | `(ln p_b - ln p_hard)/(ln p_cont - ln p_hard)` | Joint bootstrap of failure patterns |
| Shift in dB at BLER `1e-2`, hw4 | `(E_hard - E_b)/(E_hard - E_cont)` | Joint bootstrap of failure patterns |

The last two metrics measure a shift in the noise parameter at a fixed error rate, so they are the quantum and classical forms of the same quantity. For the ln p shift, `p_m` is where ln P_L of mode m, piecewise linear in ln p between grid points, crosses a target P_L. The target is the geometric mean of the hard-readout P_L at p = 0.025 and 0.03, so hard readout reaches it at p = 0.0274 by construction. The joint bootstrap resamples, at each grid point, the counts of each joint failure pattern across modes, so modes decoded on the same shots keep their correlation. Threshold crossings come from a weighted quadratic fit per distance and a parametric bootstrap.

## Commands

Run from any directory. The script needs an environment with the packages of the repository's `requirements.txt`. `PY` names the interpreter, and the environment variables below are read by `common.py`. The repository `README.md` lists the commands of the 2026-11-12 runs.

| Variable | Default | Effect |
|---|---|---|
| `RBD_WORKERS` | 11 | Worker count of every step |
| `RBD_SURFACE_WORKERS` | `RBD_WORKERS` | Worker count of `surface.py`, whose d = 11 chunks take about 1 GB each |
| `RBD_OUT` | `out/` | Folder of the step outputs |
| `RBD_RESULTS` | this folder | Folder of `results.json`, `results.txt` and `figure.png` |
| `RBD_FINAL_FLIP` | 0 | 1 adds a flip layer before the perfect final round |

```bash
PY=/path/to/python sh feasibility/readout-bit-depth/run.sh
```

With the defaults the run writes over the saved results in this folder. The steps run in order and later steps read the output folder. A single step after a full run:

```bash
cd feasibility/readout-bit-depth
/path/to/python -I -B selfcheck.py
```

`run.sh` exits with status 1 when any check fails. The 2026-11-02 run took 568 s with a load average between 30 and 50 on 12 cores, and it reproduced every number of the run before it. It ran in a synced Desktop folder, whose sync client sometimes renames a freshly written file with a `[conflicted N]` suffix. `load_json` in `common.py` moves the newest such copy back before reading and notes each restore in `run.log`. Steps write their JSON through a hidden temporary file and an atomic rename.

## Checks

- The sigma rule gives `Q(1/sigma) = p` exactly, and 2e6 samples give flip rates of 0.01002, 0.03007 and 0.05989 for p = 0.01, 0.03 and 0.06. The literal formula `1/Q^-1(1-p)` is negative; the code uses `1/Q^-1(p)`, which equals `1/Phi^-1(1-p)`.
- Every bin LLR matches the sampled `log P(bin | correct) / P(bin | flipped)` within 1.3 standard errors over 4e6 samples, and the hard LLR equals `log((1-p)/p)`.
- The quantized MI at p = 0.03 rises from 0.8056 to 0.8695, 0.8825 and 0.8855 for b = 0 to 3, below the continuous 0.8865.
- Uniform truncation puts every level on the `2^-b` grid within half a step, holds the zero bin at `2^-(b+2)`, uses at most `2^b` levels, and gives weights that never fall as `|y|` grows, for b = 1 to 8.
- The hypergraph product gives `[[13,1,3]]`, `[[41,1,5]]`, `[[85,1,7]]`, `[[145,1,9]]` and `[[221,1,11]]`, with both distances found by breadth-first search.
- Sampled faults reproduce every detector and the observable through the space-time matrix, for the surface code at d = 5 and the repetition memory at d = 7.
- Measurement edges in the built matching graph carry the per-shot bin LLR exactly, and data edges carry 3.4761, the value of `log((1-p)/p)` at p = 0.03.
- The trellis decoder agrees with brute-force coset enumeration on all 300 syndromes at d = 3, T = 3, for hard and continuous readout, with log-odds equal to 1e-14. It also agrees at d = 3, T = 5 with 2-bit readout and at d = 5, T = 3.
- The delta-method standard errors of the linear and log shares match a joint pattern bootstrap to within 2 percent at d = 7, p = 0.03.
- The hard P_L of the bit sweep matches the independent shots of the threshold sweep at p = 0.03 within 3 standard errors, at +1.6, +2.3, -1.0 and -0.4 SE for d = 3, 5, 7 and 9.
- The hw4 matrix has shape 300 by 600, column weight 3, row weight 6, rank 300 and no 4-cycles.
- BP-16 with continuous LLRs gives block error rates 0.1333 and 0.0206 at the hw4 SNR points 5.0 and 5.5 dB, against 0.1377 and 0.0211 in hw4 `results.csv`.
- The quantized Shannon limits match the BSC limit of 1.773 dB and the BI-AWGN limit of 0.187 dB from closed forms.
- Exact ML is never worse than matching on the same shots with the MI-optimal quantizer, in 15 rows of the bit sweep and 11 rows of the threshold sweep.
- Two reliability bits recover at least 90 percent of the gain in both linear and log P_L at d = 5, 7 and 9, p = 0.03.
- Uniform truncation at 2 and 5 bits is worse than the MI-optimal 2 bits on the surface code, and at 8 bits it is better. On the repetition memory with ML, uniform 8 bits is within 3 standard errors of continuous readout.
- The joint-bootstrap standard error of each hw4 dB share is at most 1.02 times the earlier formula that treated the modes as independent.

## Results

Surface code at d = 7, p = 0.03, 120,000 paired shots, matching:

| Readout | P_L | Share, linear P_L | Share, log P_L | P_b - P_cont |
|---|---|---|---|---|
| hard | 0.0793 +- 0.0008 | 0 | 0 | 0.0424 +- 0.0007 |
| 1 bit | 0.0441 +- 0.0006 | 0.831 +- 0.009 | 0.768 +- 0.012 | 0.0072 +- 0.0004 |
| 2 bits | 0.0389 +- 0.0006 | 0.953 +- 0.007 | 0.931 +- 0.010 | 0.0020 +- 0.0003 |
| 3 bits | 0.0369 +- 0.0005 | 0.999 +- 0.005 | 0.999 +- 0.007 | 0.0000 +- 0.0002 |
| continuous | 0.0369 +- 0.0005 | 1 | 1 | |

The point p = 0.03 sits on the hard-readout threshold. Below it, at d = 7 and p = 0.025 on 120,000 shots, P_L falls from 0.0384 with hard readout to 0.0186, 0.0166, 0.0156 and 0.0154. The 1-bit share there is 0.860 in linear P_L and 0.793 in log P_L, and the 2-bit share is 0.950 and 0.922.

Share of the shift in ln p at fixed P_L, which spans the whole grid from p = 0.025 to 0.035:

| d | Target P_L | p, hard | p, continuous | 1 bit | 2 bits | 3 bits |
|---|---|---|---|---|---|---|
| 3 | 0.0723 | 0.0274 | 0.0318 | 0.958 +- 0.015 | 0.961 +- 0.013 | 0.996 +- 0.008 |
| 5 | 0.0633 | 0.0274 | 0.0322 | 0.854 +- 0.014 | 0.959 +- 0.011 | 0.996 +- 0.008 |
| 7 | 0.0552 | 0.0274 | 0.0332 | 0.779 +- 0.012 | 0.936 +- 0.010 | 0.990 +- 0.007 |
| 9 | 0.0497 | 0.0274 | 0.0337 | 0.816 +- 0.011 | 0.943 +- 0.008 | 0.993 +- 0.006 |

Continuous readout tolerates a 16 to 23 percent higher p than hard readout at the same P_L. The 1-bit share is highest at d = 3 and shows no monotone trend from d = 5 to d = 9. At p = 0.03 it reads 0.884, 0.831 and 0.871 in linear P_L for d = 5, 7 and 9. The earlier table read 0.918, 0.887 and 0.831 for d = 3, 5 and 7, which looked like a steady fall, and the added d = 9 breaks it. The d = 5 hard-readout cell, 0.0822 on 120,000 shots, still sits 2.3 SE above the threshold sweep at 0.0799. With the threshold-sweep value in its place the d = 5 share would be 0.875.

MI-optimal quantizer against uniform truncation on the same shots, P_L over continuous P_L. Surface code at d = 7, p = 0.03, matching, 120,000 shots. Repetition memory at d = 7, exact ML on the truncated values, 400,000 shots:

| Reliability bits | Surface, MI-optimal | Surface, uniform | Repetition, MI-optimal | Repetition, uniform |
|---|---|---|---|---|
| 0, hard | 2.149 +- 0.030 | 2.149 +- 0.030 | 1.817 +- 0.024 | 1.817 +- 0.024 |
| 1 | 1.194 +- 0.012 | 2.545 +- 0.036 | 1.155 +- 0.010 | 2.188 +- 0.030 |
| 2 | 1.054 +- 0.009 | 1.720 +- 0.023 | 1.033 +- 0.007 | 1.549 +- 0.019 |
| 3 | 1.001 +- 0.005 | 1.480 +- 0.019 | 1.001 +- 0.005 | 1.260 +- 0.013 |
| 4 | | 1.186 +- 0.011 | | 1.115 +- 0.009 |
| 5 | | 1.100 +- 0.010 | | 1.054 +- 0.007 |
| 6 | | 1.048 +- 0.007 | | 1.018 +- 0.005 |
| 7 | | 1.028 +- 0.006 | | 1.009 +- 0.004 |
| 8 | | 1.015 +- 0.004 | | 1.006 +- 0.003 |

The uniform curve flattens at 6 to 8 bits, in line with arXiv 2411.16228. At 8 bits the surface code is still 1.5 percent above continuous readout, about 3 SE. There 59 percent of readouts fall in the zero bin, whose weight is held at 6.93 while the continuous weights of those readouts average 9.6. Since the recursion takes `q_b` at face value, matching beats it at 1 and 3 uniform bits on the same shots, 0.02283 against 0.02343 and 0.01256 against 0.01350.

Hard-readout threshold crossings, 200,000 shots per point and 100,000 at d = 11:

| Distances | Crossing p |
|---|---|
| 5 and 7 | 0.0300 +- 0.0002 |
| 7 and 9 | 0.0298 +- 0.0002 |
| 9 and 11 | 0.0294 +- 0.0003 |

With continuous readout at p = 0.035 the logical error still falls with distance, 0.0871, 0.0795, 0.0676 and 0.0629 for d = 3, 5, 7 and 9. On its own this is weak evidence for a soft threshold above 3.5 percent, since small-d crossings overestimate the threshold in this data, as the hard crossings show. That statement rests on the soft union-find threshold of 3.665 percent in arXiv 2107.13589, Table 1. Matching sits above union-find with hard readout, 2.93 against 2.637 percent.

Repetition memory at d = 7, p = 0.06, sigma = 0.6, 400,000 paired shots:

| Readout | MI | P_L exact ML | P_L matching | Matching over ML |
|---|---|---|---|---|
| hard | 0.7231 | 0.01946 +- 0.00022 | 0.02328 +- 0.00024 | 1.197, gap 21 SE |
| 1 bit | 0.8017 | 0.01238 +- 0.00017 | 0.01260 +- 0.00018 | 1.018, gap 2.8 SE |
| 2 bits | 0.8186 | 0.01107 +- 0.00017 | 0.01139 +- 0.00017 | 1.029 |
| 3 bits | 0.8227 | 0.01073 +- 0.00016 | 0.01099 +- 0.00016 | 1.025 |
| continuous | 0.8240 | 0.01071 +- 0.00016 | 0.01093 +- 0.00016 | 1.020 |

The ML share of the gain is 0.810 and 0.959 for 1 and 2 bits in linear P_L, and 0.758 and 0.945 in log P_L. The same pattern holds at d = 5 and d = 9: matching over ML is 1.16 and 1.23 with hard readout and between 1.01 and 1.05 with any soft readout.

Classical counterpart on the hw4 code, rate 1/2, 20,000 frames per point:

| Readout | Shannon limit | Share | BP-100 Eb/N0 at BLER 1e-2 | Share |
|---|---|---|---|---|
| hard | 1.773 dB | 0 | 4.125 +- 0.012 dB | 0 |
| 1 bit | 0.594 dB | 0.743 | 2.789 +- 0.012 dB | 0.735 +- 0.008 |
| 2 bits | 0.294 dB | 0.933 | 2.427 +- 0.011 dB | 0.935 +- 0.006 |
| 3 bits | 0.215 dB | 0.983 | 2.335 +- 0.009 dB | 0.985 +- 0.004 |
| continuous | 0.187 dB | 1 | 2.308 +- 0.009 dB | 1 |

The BP share errors come from the joint bootstrap. The earlier formula treated the modes as independent and gave 0.008, 0.008 and 0.007. The 1-bit crossing uses grid points that neither the hard nor the continuous crossing uses, so its error is unchanged.

One reliability bit on the repetition memory at d = 7, 1e6 paired shots for ML: the MI-optimal threshold is `|y| = 0.4605` with P_L 0.01202. The lowest P_L on the grid is 0.01195 at `|y| = 0.55`, a difference of 0.00006 +- 0.00006. P_L rises to 0.01565 at 0.15 and 0.01387 at 0.90.

## Exploratory run

The exploratory scripts gave 0.0360 and 0.0340 for 2 bits and continuous readout on the surface code at d = 7, p = 0.03. That run used one seed and 20,000 shots. Rerunning the exploratory script reproduces 0.0340 at its seed, and five further seeds give 0.0338 to 0.0380, mean 0.0360. The values here are 0.0389 and 0.0369 on 120,000 shots, so the earlier values sat about 2 standard errors low.

The exploratory repetition table at 40,000 shots read 0.0132, 0.0117 and 0.0116 for ML with 1 bit, 2 bits and continuous readout. The exploratory code on 400,000 fresh shots gives 0.0123, 0.0112 and 0.0107, the same as this run. The 1-bit threshold gap of 4 to 5 percent reported earlier shrinks to 0.5 percent at 1e6 paired shots and stays within one standard error.

## Limits

- Readout is Gaussian only. Under Gaussian readout the 1-bit logical error is flat to 0.5 percent between `|y| = 0.45` and 0.55, so the question of MI-optimal against logical-optimal thresholds has no content there. It rests on the T1-decay readout model, which is not built yet.
- Noise is phenomenological. Circuit-level noise is not tested.
- Every P_L is per memory experiment of d flip layers. These rates cannot be compared with per-round rates from long memories, such as the T = 1000 runs of arXiv 2107.13589, without conversion. Threshold crossings can be compared.
- Exact ML exists only for the repetition memory. The surface code is decoded by matching alone.
- Rebuilding the matching graph for every shot costs 0.3 to 1.2 ms per shot at d = 7, depending on machine load, so the surface-code bit sweep stops at d = 9 with 40,000 shots per point there. Thresholds per bit depth are not fitted.
- Threshold crossings drift down with distance, from 0.0317 for d = 3 and 5 to 0.0294 for d = 9 and 11. Their standard errors assume a quadratic shape for each curve.
- The paper behind the uniform baseline does not state how a soft flip probability that rounds to zero is handled. The midpoint rule used here sets the residual gap at 8 bits, and another rule could move it.
- The BLER `1e-2` points come from interpolation on a 0.25 dB grid. The 3-bit share there, 0.985, sits about 4 standard errors below 1 under the joint bootstrap.
