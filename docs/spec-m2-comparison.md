# Milestone 2 specification: calibrated comparison at equal storage

Implementer: Codex. Reviewer: Claude. Acceptance: the owner. This milestone starts after milestone 1 is accepted. It runs on the packaged code in the team repository, where `common` keeps the function names of the prototype.

## Question

At an equal number of stored bits per readout, how much of the logical error gap to continuous readout comes from each design choice: decoder-weight calibration, the quantization domain and its scale, and level placement?

The calibration review in `docs/review/2026-11-04-calibration/` motivates this question. The saved result that 2 MI-optimal bits match 6 bits of uniform truncation reproduces against the prototype baseline. With calibrated weights on the prototype grid, with 2^(b-1)+1 levels, the match moves to about 5 bits on the surface code at d = 7. On the released grid with 2^b levels, the quantized mutual information of `mi2` is already reached at 4 bits. A uniform quantizer of the readout magnitude is at most about one paired standard error worse than the MI-optimal one at 2 and 3 bits.

## Model

| Item | Setting |
|---|---|
| Readout | y = (1 - 2s) + sigma N(0,1). Continuous LLR 2y/sigma^2. Soft flip probability q(y) = 1/(1 + exp(2abs(y)/sigma^2)) |
| Noise | Phenomenological bit flips with probability p before each of T = d noisy rounds, then one perfect final round, as in the prototype |
| Round convention | Unchanged from the prototype. No flip layer sits between the last noisy round and the perfect final round, so the last noisy readout carries no information. Every arm shares the convention, so the comparison between arms is unaffected. P_L is reported per memory experiment |
| Storage | Every quantized arm stores the sign plus b magnitude bits. Tables report b and the number of distinct magnitude levels |

## Arms

| Arm | Bins | Decoder weight | Magnitude levels |
|---|---|---|---|
| `cont` | None | 2abs(y)/sigma^2 | Continuous |
| `hard` | One | `quantizer(sigma, 0)` | 1 |
| `mi{b}` | MI-optimal thresholds on abs(y) from `quantizer(sigma, b)` | Calibrated | 2^b |
| `us{b}` | Thresholds k Delta on abs(y), k = 1 to 2^b - 1. Delta minimizes minus `quantized_mi` over `np.linspace(1e-3, 3/(2^b - 1) + 0.5, 3000)`, then bounded Brent with `xatol` 1e-10 between the grid neighbours of the best point, as `us_delta` in `docs/review/2026-11-04-calibration/surface/diag_surface.py`. `us1` reuses the `mi1` threshold and table, since the two agree to 1e-8 | Calibrated | 2^b |
| `pc{b}` | Released grid on q. Levels j s with s = 0.5/(2^b - 1), j = 0 to 2^b - 1, q rounded to the nearest level | Calibrated | 2^b |
| `pz{b}` | Released grid on q | log((1 - q_b)/q_b). A zero level is held at s/4 | 2^b |
| `pg{b}` | Released grid on q | log((1 - q_b)/q_b). A zero level is replaced by 2.220446049250313e-16, as in commit fba86b4 of the released code | 2^b |
| `ur{b}` | Prototype grid on q, step 2^-b | `common.uniform_llr`, unchanged | 2^(b-1)+1 |

Calibrated weight means log P(bin | correct sign) / P(bin | flipped sign) from `bin_probs`, with the bin edges mapped to abs(y). A q boundary q_k maps to abs(y) = (sigma^2/2) ln((1 - q_k)/q_k). For the released grid the q boundaries are (k + 1/2) s for k = 0 to 2^b - 2. Any weight below 1e-6 is clamped to 1e-6 before matching, as in the prototype.

| Family | b values |
|---|---|
| `mi`, `us` | 1 to 4 |
| `pc`, `pz`, `pg` | 1 to 8 |
| `ur` | 1 to 8, at the anchor cell only |

## Runs and shots

A run is one code, d, setting and decoder. All arms of a run decode the same shots.

| Code and decoder | d | Settings | Shots per run |
|---|---|---|---|
| Surface, per-shot matching | 5, 7 | p = 0.030 | 1000000 |
| Surface, per-shot matching | 5, 7 | p = 0.025, 0.035 | 400000 |
| Surface, per-shot matching | 9 | p = 0.025, 0.030, 0.035 | 400000 |
| Repetition memory, exact trellis ML | 5, 7, 9 | sigma = 0.5, 0.6, 0.7 at p = 0.06 | 2000000 |
| Repetition memory, per-shot matching | 5, 7, 9 | sigma = 0.5, 0.6, 0.7 at p = 0.06 | 1000000, chunks 0 to 49 of the ML run |

Every surface run uses sigma = `sigma_for_flip(p)`. The anchor run is the surface code at d = 7, p = 0.030.

Surface chunks hold 4000 shots and repetition chunks hold 20000. Each chunk calls `common.sample` once with its own generator, and chunk c holds the shots that follow chunk c - 1.

The planned load is about 170 million surface matching decodes, 610 million trellis decodes and 300 million repetition matching decodes, about 23 single-core hours and 7 hours of wall time at the throughput the review measured. Before the full run, time one surface chunk at d = 5, 7 and 9 and one repetition chunk at d = 9 with the full worker pool, and write the projected wall time to the manifest. Run the anchor first. If the projection exceeds 24 hours, set the three d = 9 surface runs to 200000 shots, chunks 0 to 49, before any d = 9 count exists, and record both projections. Sampling has no data-dependent stopping.

## Seeds

The root seed is 20261110. Chunk c of a run draws from `np.random.default_rng([20261110, code, d, setting, c])`. code is 1 for the surface code and 2 for the repetition memory. setting is the 0-based position of p in [0.025, 0.030, 0.035] for the surface code, and of sigma in [0.5, 0.6, 0.7] for the repetition memory. Chunk c of the anchor run therefore uses `[20261110, 1, 7, 1, c]`. The ML and matching runs of a repetition setting share chunks.

These roots are not reused for evaluation: 20261102 in `surface.py`, 20261103 in `repetition.py`, 20261104 in `classical.py`, 20261105 in `report.py`, and the review's 20261104, 61104729, 4112026 and 77104. The regression check below reuses the review's surface stream on purpose.

## Checks before the full run

| Check | Expected |
|---|---|
| Level counts | 2^b distinct q levels on the released grid, and 2, 3, 5, 9, 17, 33, 65, 129 for `ur{b}`, b = 1 to 8 |
| Zero weight of `pg{b}` | 36.04 within 0.01 |
| Shared partitions | `pc{b}`, `pz{b}` and `pg{b}` assign every one of 10^5 readouts to the same bin |
| Weight tables | `pc4`, `us2` and `mi2` cell probabilities at p = 0.03 agree with 10^7 readouts y = 1 + sigma N(0,1) from one generator `[20261110, 99]` shared by the three tables, every cell within 4 standard errors |
| `us1` against `mi1` | The searched Delta equals the `mi1` threshold within 1e-6 |
| Regression | At the anchor setting, 30 chunks of 4000 shots, chunk c seeded with `[20261104, 2, 7, c]`. The 2 is the review's run tag. `us2` uses Delta = 0.21732968607216754, the value under `meta.us2.delta` in `docs/review/2026-11-04-calibration/surface/result_full.json`. The failure counts of `cont`, `mi2`, `us2` and `ur6` are 4298, 4491, 4524 and 4509, and the per-shot bits equal `np.unpackbits(fails, axis=0, count=shape[0])` of `fails_full_d7.npz` beside it. Milestone 1 keeps the order of random draws, so any difference fails the check, and its cause is fixed before the full run |
| Smoke run | Every run at one chunk completes, and the summary script runs on its output |

## Analysis

Statistics come from the paired failure indicators of a run.

| Quantity | Method |
|---|---|
| P_L | Wilson 95 percent interval |
| Paired difference of two arms | n10 and n01 discordant counts, standard error sqrt(n10 + n01 - (n10 - n01)^2/n)/n |
| Ratio to `cont` | R = k_arm/k_cont with 95 percent interval R exp(plus or minus 1.96 s), s^2 = (n10 + n01)/(k_arm k_cont). At the anchor run, 2000 bootstrap resamples of the 250 chunks with generator `[20261110, 98]` give a standard deviation of log R within 15 percent of s for every arm. If any arm misses, every ratio interval in the report uses the chunk bootstrap percentile interval instead |

Primary outcome 1, bits needed. For each run and family, classify every b by its ratio interval. It is within 1.05 when the upper end is at most 1.05, beyond 1.05 when the lower end is above 1.05, and unresolved otherwise. Bits needed at 1.05 is the smallest b such that b and every larger b of the family are within 1.05. Report not reached when the largest b of the family is not within. Beside it, report the smallest b whose point estimate is at most 1.05, and the list of unresolved b. Report the same at 1.02. Intervals are per comparison, with no adjustment across runs, families or margins. Bits needed depends on the shots of a run, so any statement about a trend across d, p or sigma uses the ratios and their intervals.

Primary outcome 2, decomposition. For each run at b = 2, 3 and 4, split the excess of `pz{b}` over `cont` into four paired terms, each with its standard error. The terms add up to `pz{b}` minus `cont`.

| Term | Pair |
|---|---|
| Calibration | `pz{b}` minus `pc{b}`, same bins |
| Domain and scale | `pc{b}` minus `us{b}`, same number of codes. `pc` spaces levels evenly in q on the fixed released grid, and `us` spaces thresholds evenly in abs(y) with Delta chosen by mutual information, so the term includes the choice of scale |
| Level placement | `us{b}` minus `mi{b}`, same number of levels |
| Residual | `mi{b}` minus `cont` |

The decomposition starts from `pz` because the paper text gives no zero rule, and the 36-nat weight of `pg` forbids those matching edges in this model. `pg` is reported beside it as the released procedure.

Secondary outcomes. For every arm and setting, the quantized mutual information and the mismatched rate at unit scale, R1 = 1 - sum over bins k of [P(k, correct) log2(1 + exp(-w_k)) + P(k, flipped) log2(1 + exp(w_k))], with P from `bin_probs` and w_k the arm's stored weight magnitude. R1 equals the mutual information for calibrated arms, and `cont` uses `continuous_mi`. For each run, report Kendall's tau-b between each measure and P_L over the quantized arms, with ties in the measure kept as ties. List every pair of arms whose order by the measure is opposite to their order by P_L while their paired P_L difference exceeds 2 standard errors. On the repetition memory, report the gap between exact ML and matching for every arm on chunks 0 to 49.

## Outputs

`<code>` is `surface` or `repetition`. `<setting>` is `p0.025`, `p0.030`, `p0.035`, `s0.5`, `s0.6` or `s0.7`. `<decoder>` is `matching` or `ml`.

| Path | Content |
|---|---|
| `results/m2/manifest.json` | Commit, package versions, seeds, shots, chunk sizes, worker count, the runtime projection and the measured runtime of every run |
| `results/m2/<code>_d<d>_<setting>_<decoder>.json` | n, the arm list, each arm's b, levels, thresholds, weight table and Delta where used, and `common.tally_to_json` of the paired tally |
| `results/m2/<code>_d<d>_<setting>_<decoder>_fails.npz` | The (shots, arms) failure array packed with `np.packbits(axis=0)`, its shape and the arm list |
| `results/m2/summary.csv` | One row per run and arm: code, d, setting, decoder, arm, family, b, levels, n, k, p_l, p_l_lo, p_l_hi, ratio, ratio_lo, ratio_hi |
| `results/m2/figures/` | Ratio to `cont` against stored bits per family for every run, decomposition bars at b = 2, 3 and 4, and the bits-needed table |
| `docs/results-m2.md` | Both primary outcomes with numbers for every run, the secondary outcomes, and every deviation from this specification |

Every figure and table regenerates from the saved counts with one command.

## Completion criteria

| Criterion | Evidence |
|---|---|
| All checks before the full run pass | Test log |
| Every run used its declared shots, or the recorded d = 9 reduction | Manifest |
| The regression at the anchor setting holds bit for bit | Test log |
| Both primary outcomes are reported for every run, ML and matching included | `docs/results-m2.md` and `summary.csv` |
| Figures regenerate from saved counts | The command and its output |

The review then reproduces one run independently at reduced shots and checks the weight tables, the pairing and the decomposition arithmetic.

## Out of scope

T1 decay during readout, circuit-level noise, d = 11, and any change to the round convention. T1 decay is milestone 3 and starts from the arm set that survives this comparison.
