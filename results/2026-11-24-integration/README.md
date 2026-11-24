# Repetition integration

The repetition grid now separates readout loss from decoder loss. The cross-system contrast figure uses current surface and repetition results with the final data-flip layer.

## Inputs

| System | Saved input |
|---|---|
| Surface | Completed distance 7 anchor at data-flip probability 0.03 |
| Repetition | Distance 7, two reliability bits, readout noise 0.6 |
| LDPC | HW4 code, two reliability bits, BP at 2.5 dB |

Original raw counts remain unchanged. `figure6-inputs.json` in the LDPC result folder records panel sources, hashes and paired differences.

## Analysis

Readout loss compares quantized ML with continuous ML. Decoder loss compares Matching with quantized ML. Their total uses the covariance between both terms.

Rounded probability weights give mismatched trellis inference. Those rows have no true-channel loss decomposition. Zero observed disagreements alone leave uncertainty unresolved.

Each paired 95 percent interval applies to one comparison. Three-bit repetition results retain unresolved settings. A small decoder penalty leaves a separate readout penalty.

## Validation

The integrated suite passed 111 tests. The tests cover saved-input checks, loss covariance, decoder round conventions and current cross-system sources.

Input validation includes decoder order and discordance triangle inequalities. These are necessary joint-count checks. They do not establish full joint feasibility for arbitrary supplied tables.

The manifest records source, input and output hashes. The earlier integration manifest remains a record of the previous release.

## Reproduction

```bash
python experiments/repetition_calibrated_gap.py analyze --sigma 0.5
python experiments/repetition_calibrated_gap.py analyze --sigma 0.6
python experiments/repetition_calibrated_gap.py analyze --sigma 0.7
python experiments/repetition_calibrated_gap.py compare
python experiments/ldpc_figures.py
python -m pytest -q tests
```
