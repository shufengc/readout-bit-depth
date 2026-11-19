# Milestone 1 specification: baseline audit and packaging

The repository owner accepts the milestone after independent review. This milestone changes no numerical behavior. Every fix that would change a result is recorded here and carried into milestone 2.

## Question

Does the prototype in `feasibility/readout-bit-depth/` reproduce from a fresh checkout of the team repository, and does each function do what its documentation states?

## Precondition

The team repository `shufengc/readout-bit-depth` exists. Its first commit holds `feasibility/readout-bit-depth/` byte-identical to the 2026-11-02 run, `docs/` including `docs/review/2026-11-04-calibration/`, `PLAN.md` and `requirements.txt`. Every diff named below is the diff against that commit.

## Inputs

| Input | Location |
|---|---|
| Prototype source | `common.py`, `surface.py`, `repetition.py`, `classical.py`, `selfcheck.py`, `report.py`, `run.sh` |
| Parity-check matrix | `parity-check.csv`, the (600,300) code used by `classical.py` |
| Saved baseline | `results.json`, `results.txt`, `figure.png`, `out/` from the 2026-11-02 run with 84 passing checks |
| Environment | Python 3.12, packages pinned in `requirements.txt` |
| Review findings | `docs/review/2026-11-04-calibration/README.md` |

## Tasks

1. Snapshot. Record the SHA-256 of every source and result file, the Python version, the versions of numpy, scipy, PyMatching, ldpc, stim and matplotlib, and the machine. Copy the saved results to `results/baseline/` with this manifest.
2. Package into the layout in `PLAN.md`. Move the modules to `src/`, the entry points to `experiments/`, and every shot, frame, chunk and seed constant to `configs/`. Keep every module and public function name, so `common.py` becomes `src/<package>/common.py` with the same functions. Keep module behavior and the order of random draws unchanged.
3. Remove machine-specific settings. Replace the absolute interpreter path in `run.sh`. Make the output directory and the worker count configurable, with `WORKERS = 11` in `common.py` as the default. Keep `restore_synced` only behind an option, since it exists for iCloud sync conflicts.
4. Pin only what Project 1 imports. Add pytest as a development dependency.
5. Add tests in `tests/`, listed below, without changing any source behavior.
6. Reproduce. Run the full pipeline from a fresh clone into a new output directory and compare every number in `results.json` with the baseline.
7. Audit. Read every function against its docstring and record each finding in `docs/audit-m1.md`, with the known items below confirmed or refuted first.

## Tests

| Test | Expected |
|---|---|
| `bin_probs` cell probabilities for `quantizer(sigma, b)`, b = 0 to 3, p = 0.03 | Sum to 1 within 1e-12. Agree with 10^7 readouts y = 1 + sigma N(0,1) drawn from `np.random.default_rng([20261105, 1])`, every cell within 4 standard errors |
| `quantizer` at p = 0.03 | Thresholds 0.395 for b = 1 and 0.178, 0.389, 0.700 for b = 2, within 1e-3 |
| `trellis_ml` against `brute_force_ml` | On 2000 random cases each for d = 3 and 4, T = 2 and 3, with hard, 2-bit and continuous LLRs, the log posterior odds agree within 1e-9. Decisions agree on every case whose brute-force log odds exceed 1e-9 in magnitude. At d = 4 quantized readouts give exact ties, where the sign of a zero is arbitrary |
| Level count of `uniform_llr` | 2, 3, 5, 9, 17, 33, 65 and 129 distinct magnitudes for b = 1 to 8. This documents the current grid |
| Zero bin of `uniform_q` | Held at 2^-(b+2). This documents the current rule |
| Matching weights | No weight below 1e-6 reaches PyMatching |
| Pipeline smoke run | A smoke config in `configs/` gives every cell one chunk. `surface`, `repetition`, `classical` and `report` each exit 0 on it, in under two minutes in total. `selfcheck` runs on the same output, and its 19 construction checks from `invariants()` pass. Its reference checks are not expected to pass at reduced shots |

## Known audit items

| Item | Location | Status to record |
|---|---|---|
| The uniform grid uses step 2^-b and 2^(b-1)+1 levels. The released code of the cited paper uses step 0.5/(2^b - 1) and 2^b levels | `common.uniform_q` | Confirmed by review. Milestone 2 adds the released grid as separate arms and keeps this one unchanged |
| App. G of the paper gives no grid and no zero rule. The step 2^-b and the zero held at 2^-(b+2) are the prototype's own reading. The released code at commit fba86b4 uses step 0.5/(2^b - 1) and replaces a zero by 2.2e-16 | `common.uniform_q` docstring, `surface.py` and `repetition.py` docstrings, the section 3 header written by `report.py` | Correct the text in milestone 1, leaving every number unchanged |
| The bin with q rounded to 1/2 gets weight 0, which matching clamps to 1e-6, so its sign is ignored | `common.uniform_llr`, `matching_per_shot` | Document |
| The self-check bounds the uniform level count by 2^b. The actual count is 2^(b-1)+1, which equals 2^b only at b = 1 | `selfcheck.py` | Leave `selfcheck.py` unchanged. The exact count is the level count test in `tests/` |
| The last noisy round carries no information, since no flip layer sits between it and the perfect final round, which reads the same data state | `common.py` header | Keep. Milestone 2 uses the same convention |
| `matching_per_shot` builds one matching per shot | `common.py` | Record the throughput at d = 7 and d = 9 for milestone 2 planning |

## Completion criteria

| Criterion | Evidence |
|---|---|
| A fresh clone runs with one documented command | The command and its log |
| All 84 checks of the saved run pass, plus the new tests | Test output |
| The reproduction matches the baseline | A table of every number in `results.json` except the `seconds` block, baseline against new run. Equal values are expected with identical seeds and package versions. Any difference is listed with its cause |
| Every known audit item has a status | `docs/audit-m1.md` |
| No result-changing edit | The diff touches packaging, configuration, tests and documentation only |

## Out of scope

New arms, new settings, protocol changes and fixes to the uniform baseline. These belong to milestone 2.
