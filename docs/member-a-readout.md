# Gaussian readout and quantizer calibration

Each noisy check reading has a sign and a magnitude. The sign supplies the hard decision. The magnitude is assigned to a reliability bin, whose table entry sets the strength of the evidence. A readout with `b` reliability bits takes `b + 1` stored bits, including the sign.

The shared implementation is [readout_quantization.py](../feasibility/readout-bit-depth/readout_quantization.py). It reuses the Gaussian channel, likelihood, and MI calculations in the prototype. For a bin, the calibrated weight is the log ratio of its conditional probabilities under the two input bits. The table is built for a fixed readout noise `sigma` and can be reused across all shots with that noise.

| Arm | Reliability bins | Decoder weight |
|---|---|---|
| `hard` | One | Calibrated |
| `cont` | Continuous | Signed `2y/sigma²` |
| `ur{b}` | Legacy q grid, `2^(b-1)+1` levels | Rounded q, with zero replaced by one quarter of the grid step |
| `uc{b}` | Same bins as `ur{b}` | Calibrated |
| `pg{b}` | Full uniform q grid, `2^b` levels | Rounded q, with zero replaced by machine epsilon |
| `pz{b}` | Same bins as `pg{b}` | Rounded q, with zero replaced by one quarter of the grid step |
| `pc{b}` | Same bins as `pg{b}` | Calibrated |
| `us{b}` | `2^b` bins on the readout magnitude, with equally spaced thresholds | Calibrated |
| `mi{b}` | `2^b` bins on the readout magnitude, with freely spaced thresholds | Calibrated |

On the symmetric channel, `q` is the model-based probability that a single hard decision is wrong under equal input priors. Both `us` and `mi` use mutual information to select thresholds. `us` optimizes the shared step size and `mi` numerically searches threshold positions individually. MI is determined by the partition. The output also reports the unit-scale rate, which accounts for the chosen decoder weights and equals MI for calibrated weights.

## Decoder handoff

`build_readout(sigma, name)` returns thresholds in increasing order, the weight table, the number of stored bits, the number of reliability levels, MI and the unit-scale rate. Use `bin_index(y)` for the reliability code and `signed_llr(y)` for decoder input. Positive LLR supports bit 0.

- Surface Code uses the hard sign to form detection events, then uses the LLR magnitude as the measurement-edge weight. The existing Matching implementation floors near-zero weights at \(10^{-6}\).
- Repetition Code uses the same table in Matching and the signed entries in the trellis. The trellis uses the true emission likelihood for calibrated and continuous readout. For rounded-probability weights it uses the supplied approximate emission likelihood.
- Classical LDPC can pass the signed entries to the existing soft-information BP pathway. Its channel noise is set by the LDPC experiment.

## Reproduce the paired pilot

From the repository root, with the Python environment in the [README](../README.md) active:

```text
python -m pytest -q tests
python experiments/calibrated_readout.py --bits 2 --chunks 30 --workers 6 --out surface-d7-p030-b2.json
python experiments/calibrated_readout.py --code repetition --decoder ml --bits 2 --chunks 6 --workers 2 --out repetition-d7-s06-b2.json
python experiments/calibrated_readout.py --code repetition --decoder matching --bits 2 --out repetition-matching-smoke.json
```

The runner uses the M2 evaluation seeds and defaults to the original final-round convention. Use `--final-flip` to add a data-flip layer before the perfect final syndrome, as in the Surface Code and Repetition Code distance scans. Each chunk draws one set of shots for all arms. Repetition runs with the same distance, noise, round convention, and chunk index share shots across Matching and the trellis. Each JSON records the environment, settings, thresholds, decoder weights, and failure counts. Paired contrasts report which arm alone failed on each discordant shot. The single-setting ratio intervals use the analytic approximation in the M2 specification.

The default tests check the legacy and full grids, shared partitions, hard and continuous references, and agreement of predicted bin probabilities with ten million simulated channel draws. The Surface Code regression uses the first saved review chunk. Set `RBD_FULL_ANCHOR_REGRESSION=1` before running pytest to compare all 120,000 archived shots for the four reference arms.

## How to interpret the contrasts

| Pair | What changes |
|---|---|
| `ur2` vs `uc2` | Legacy weight calibration on identical bins |
| `pz2` vs `pc2` | Weight calibration on identical full-grid bins |
| `pc2` vs `us2` | Quantization domain and scale with the same level count and calibration rule |
| `us2` vs `mi2` | Threshold placement with the same level count and calibration rule |
| `mi2` vs `cont` | Remaining quantization penalty |

## Pilot results

Each row below uses 120,000 paired shots with two reliability bits and one sign bit. The percentage-point differences subtract the right arm's logical error rate from the left arm's rate. Brackets give paired 95% normal intervals.

| Setting | Continuous failures | `us2` failures | `mi2` failures | Legacy calibration `ur2 − uc2` | Threshold placement `us2 − mi2` |
|---|---:|---:|---:|---:|---:|
| [Surface Matching at d=7, p=0.03](../results/member-a/surface-d7-p030-b2.json) | 4216 | 4415 | 4416 | +1.852 [+1.727, +1.976] | −0.001 [−0.049, +0.047] |
| [Repetition trellis at d=7, p=0.06 and sigma=0.6](../results/member-a/repetition-d7-s06-b2.json) | 1265 | 1310 | 1302 | +0.370 [+0.313, +0.428] | +0.007 [−0.021, +0.034] |

Calibration lowered the legacy logical error rate in both settings. The intervals for threshold placement include zero in both settings. A [20,000-shot repetition Matching run](../results/member-a/repetition-matching-smoke.json) also verified the handoff for the alternative decoder.

The standard suite passed all 26 tests with the pinned Python 3.12 environment. The full 120,000-shot reference regression matched every failure indicator for the four reference arms under Python 3.11. The independent Surface pilot and repetition Matching smoke run also used Python 3.11. The repetition trellis pilot produced identical paired tallies under both environments. The result files record each run's versions.

The pilot covers selected settings for validating the quantizer handoff. The full [M2 specification](spec-m2-comparison.md) defines the team sweep and its reporting criteria.

## Follow-up with the final flip layer

The follow-up uses the same Surface Code setting and round convention as Package B at distance 7 and data-flip probability 0.03. There are seven noisy check rounds, with one additional data-flip layer before the perfect final syndrome. The evaluation uses a separate stream from the Package B scan. A 4,000-shot replay of Package B's first evaluation chunk at the same setting reproduced all failure counts and paired disagreements for hard, `mi2`, and continuous readout.

```text
python experiments/calibrated_readout.py --code surface --decoder matching --distance 7 --noise 0.03 --bits 2 --final-flip --chunks 30 --workers 8 --out surface-d7-p030-b2-final-flip.json
```

All arms used the same 120,000 shots. Each quantized arm below uses three stored bits, including one sign bit. The [full result file](../results/member-a/surface-d7-p030-b2-final-flip.json) records all nine arms, the seed, and package versions.

| Readout | Reliability levels | Failures | Logical error rate | Ratio to continuous, paired 95% interval |
|---|---:|---:|---:|---:|
| Continuous | Continuous | 5,016 | 4.180% | 1.0000 |
| Legacy uniform (`ur2`) | 3 | 8,933 | 7.444% | 1.7809 [1.7376, 1.8252] |
| Same bins with calibrated weights (`uc2`) | 3 | 6,493 | 5.411% | 1.2945 [1.2672, 1.3224] |
| Calibrated uniform magnitude (`us2`) | 4 | 5,210 | 4.342% | 1.0387 [1.0233, 1.0542] |
| Calibrated MI-optimized magnitude (`mi2`) | 4 | 5,261 | 4.384% | 1.0488 [1.0330, 1.0650] |

Calibrating the legacy bins lowered the error rate by 2.033 percentage points, with a paired 95% interval of [1.897, 2.170]. On the full probability grid, replacing representative weights in `pz2` with calibrated weights in `pc2` lowered it by 1.582 percentage points, with an interval of [1.464, 1.699]. For the calibrated magnitude quantizers, the difference `us2 − mi2` was −0.043 percentage points, with an interval of [−0.095, +0.010]. Both magnitude quantizers have point estimates within 5% of continuous readout. Both intervals cross the 1.05 ratio target, so two reliability bits remain unresolved at this setting under the proposal criterion.

For follow-up runs, use the same `Readout` object for a given arm and noise setting across both decoders. Compare `us2` and `mi2` for the placement question, and `ur2` and `uc2` for the calibration question. For comparisons against exact trellis decoding, use a calibrated arm or continuous readout as the exact reference.
