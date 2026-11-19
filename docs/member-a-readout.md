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

The runner uses the M2 evaluation seeds and original final-round convention explicitly. Each chunk draws one set of shots for all arms. The same repetition distance, noise, and chunk index produce the same shots for Matching and the trellis. Each JSON records the environment, settings, thresholds, decoder weights, and failure counts. Paired contrasts report which arm alone failed on each discordant shot. The single-setting ratio intervals use the analytic approximation in the M2 specification.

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
