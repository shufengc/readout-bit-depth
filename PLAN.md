# Readout bit depth

Project 1 is selected. The group agreement, the repository assignment and the shared proposal PDF are kept with the course records, outside the repository. This plan covers the next experiments.

## Status

| Item | State |
|---|---|
| Working code | `feasibility/readout-bit-depth/`, six Python modules and `run.sh` |
| Saved baseline | `results.json`, `results.txt`, `figure.png` and per-step files in `out/` |
| Recorded checks | 84 passed in the saved 2026-11-02 run |
| Current inspection | Code and saved outputs inspected on 2026-11-04 |
| Calibration review | Source audit and paired diagnostics on fresh seeds, 2026-11-04, in `docs/review/2026-11-04-calibration/` |
| Specifications | `docs/spec-m1-baseline.md` for the audit and packaging, `docs/spec-m2-comparison.md` for the calibrated comparison |
| Repository | github.com/shufengc/readout-bit-depth, private, baseline commit `02a9b67` |
| Pull request 1 | Merged on 2026-11-12: a Linux reproduction of the baseline, a round convention switch and a distance scan of the repetition memory, described in `docs/results-2026-11-12.md` |
| Course dates | Proposal due 2026-11-25. Presentation on 2026-12-08, 25 minutes, slides only, no report |
| Team sync | Weekly on Thursday, next on 2026-11-19 |

## Research question

How much readout precision does syndrome decoding need after quantizer bins and decoder likelihoods are calibrated consistently?

The core result is logical error versus stored readout bits, with a fair uniform baseline, an optimized quantizer and continuous readout. The repetition-memory trellis decoder separates quantization loss from matching loss. The classical LDPC result supplies course context.

The existing surface-code result at distance 7 puts two optimized reliability bits close to six bits of rounded probability. Both schemes also carry a sign bit. The calibration review measured the separate effects on fresh paired shots:

- The prototype's uniform grid uses 2^(b-1)+1 levels. The released code of the cited paper uses 2^b levels, and replaces a zero probability by 2.2e-16, a rule the paper text does not state.
- Calibrated weights on the same bins remove 38 to 72 percent of the prototype baseline's excess over continuous readout at distance 7.
- With calibrated weights on the prototype grid, two optimized bits match about five bits of uniform truncation on the surface code at distance 7 and four bits at distance 5.
- A uniform quantizer of the readout magnitude with all 2^b codes and calibrated weights is at most about one paired standard error worse than the optimized quantizer at two and three bits.

The project result is therefore a decomposition of the gap at equal storage into calibration, quantization domain and level placement. Milestone 2 measures it.

Pull request 1 adds a second axis. On the repetition memory with exact ML, the log of the ratio to continuous readout grows linearly with d for every quantizer, and each added bit divides the slope by 3 to 5. Thresholds chosen by the Bhattacharyya parameter change logical error by at most 1.6 percent against the MI-optimal ones. The talk carries two results: the decomposition at equal storage, and the growth of the penalty with distance for each bit count.

## Experiments

| Order | Work | Completion evidence |
|---|---|---|
| 1 | Preserve the current code and results, record hashes and package versions, reproduce the baseline in an isolated output folder | A manifest, a run command, check results and a comparison with the saved baseline |
| 2 | Audit the uniform baseline against the paper and available reference code. Count total bits, usable levels and the sign consistently | A table of bin boundaries, levels, bit budgets and decoder weights |
| 3 | Compare rounded probabilities, the same bins with calibrated likelihoods, a uniform quantizer using the full level budget, and the MI-optimized quantizer | Paired error counts and confidence intervals at equal storage budgets |
| 4 | Repeat the comparison on repetition memory with exact inference and on the surface code with matching | Results at distances 5, 7 and 9 across several noise levels, with independent evaluation seeds |
| 5 | Add noise-grid points around observed crossings for hard, one-bit, two-bit and continuous readout | Crossing estimates with uncertainty. Distance 11 is added only if smaller sizes leave the conclusion unresolved |
| 6 | Assemble the presentation and reproduction instructions | Every headline figure regenerates from saved counts and documented settings |

Rows 1 and 2 are specified in `docs/spec-m1-baseline.md`. Rows 3 and 4 are specified in `docs/spec-m2-comparison.md`. The source comparison of row 2 is done in the calibration review.

For calibrated bins, use the log ratio of the two conditional bin probabilities. Check those probabilities against direct numerical integration or simulation. Keep calibration samples separate from evaluation samples. The rounded-probability baseline retains its original weights as a separate comparison.

Use the same noise realizations across readout modes and report paired differences. Show both the physical storage budget and the number of usable reliability levels. Report per-memory logical failure rates with the number of rounds.

The current protocol has a perfect final syndrome immediately after the last noisy readout. That last noisy readout supplies no additional information. Preserve this convention in the baseline reproduction and choose one explicit convention for all new experiments. If the protocol changes, rerun every comparison under the new convention. Pull request 1 adds the other convention as `RBD_FINAL_FLIP=1`, a flip layer before the final round. Its full run shows every ratio to continuous readout within errors of the baseline convention.

Sampling stops at a declared shot limit or a declared precision target. If an effect remains unresolved, report the interval and the shot limit. Tests verify the calculation and reference cases; the measured improvement is an experimental outcome.

## Schedule

| Dates | Work |
|---|---|
| Nov 12 to 18 | Every member runs the baseline on their own machine. A delivers the threshold and weight tables of the milestone 2 arms with their checks. B times one surface chunk at d = 5, 7 and 9 and runs the anchor. C sets up the repetition runs at sigma = 0.5, 0.6 and 0.7. D runs the LDPC code on the same tables. The proposal draft is circulated |
| Nov 19 to 25 | The sync of Nov 19 settles the open decisions below. Full milestone 2 runs. Proposal submitted by Nov 25 |
| Nov 26 to Dec 2 | Analysis and figures from saved counts. Extensions start only after the core runs: readout with T1 decay for A, the surface distance trend at d = 9 and 11 for B, a 4-bit arm at d = 11 for C, min-sum for D |
| Dec 3 to 7 | Slides merged at the sync of Dec 3, then a dry run. About six minutes per member |
| Dec 8 | Presentation |

## Open decisions

For the sync of 2026-11-19.

| Decision | Proposed | Reason | Risk |
|---|---|---|---|
| Round convention of milestone 2 | The final flip layer for every new run. The regression at the anchor keeps the baseline convention | One convention across the talk, the last readout carries information, and the ratios agree between the two conventions | Absolute rates of the calibration review are no longer directly comparable |
| Packaging into `src/` in milestone 1 | Drop it | Pull request 1 already gives a portable run script, configurable outputs and a reproduction on a second platform, and the deliverable is a talk | Entry points stay in the prototype folder |
| Sync of 2026-11-26 | Move to 2026-11-25 | Nov 26 is Thanksgiving | Nov 25 is the proposal deadline |

## Scope

The required deliverable is the Gaussian readout comparison with calibrated baselines, exact repetition-memory inference and surface-code validation. A reduced or absent gain after calibration is a reportable result about decoder weights and quantizer design.

T1 decay during readout is the first extension after the core comparison. Start with one decay parameter and Gaussian measurement noise. Validate the zero-decay limit against the existing Gaussian implementation. Asymmetric readout needs likelihoods for each syndrome value directly; the current sign and absolute-value rule requires a separate justification in that model.

Large-distance trellis runs, circuit-level noise and hardware execution are stretch work. The first milestone is a reproducible comparison on the existing laptop.

## Repository

The team repository is `shufengc/readout-bit-depth` on GitHub. The initial contents come from the selected feasibility folder. Keep the baseline snapshot and its manifest before changing the code.

| Path | Purpose |
|---|---|
| `src/` | Readout models, quantizers, code construction, decoders and statistics |
| `experiments/` | Small benchmark and full-sweep entry points |
| `configs/` | Noise models, distances, bits, seeds, shots and worker limits |
| `tests/` | Mathematical checks, brute-force references and regression cases |
| `results/baseline/` | Saved baseline counts and manifest |
| `docs/` | Experiment specifications, sources, review findings and report |

Repository preparation includes replacing the absolute interpreter path in `run.sh`, adding configurable output directories and worker counts, and pinning only the packages used by Project 1. The first reproduction must run from a fresh checkout without paths to the course workspace.

Commit source, configuration, the small parity-check matrix, compact result tables and figure-generation scripts. Exclude the virtual environment, caches, unrelated homework submissions and group screenshots from the team repository. Save large run outputs separately with hashes in the experiment manifest.

## Agent responsibilities

Recommended division for this project:

| Role | Responsibility | Deliverable |
|---|---|---|
| Claude | Experiment planning, source comparison and review of the scientific claims | A bounded experiment specification and a review tied to evidence |
| Codex | Code changes, tests, experiment execution, statistics and figure generation | A reviewable diff, commands, logs and result files |
| Owner | Scope, task assignment and acceptance of reviewed results | Accepted task and merge decision |

This allocation is a workflow choice. Both tools can plan, implement and review. The earlier prototype was produced through Claude, so Codex first audits that existing baseline. Claude then reviews new Codex changes against the agreed experiment specification.

One experiment specification records the question, assumptions, baselines, parameters, seed policy, outputs and completion criteria. Codex implements that experiment, runs the checks and records the commands. Claude reviews the diff, mathematical assumptions and raw counts, then reproduces a small case independently. Codex resolves the findings and reruns the affected checks.

Use separate branches or worktrees after Git setup, and separate output directories for every run. One agent writes each code change. Planning and review can run alongside implementation without editing the same files. A changed scientific assumption updates the specification before another full sweep.

Use one implementation session and one review session per milestone. Additional agents are reserved for distinct unresolved questions. Agent agreement alone does not establish correctness; brute-force cases, reference equations and fresh runs supply the evidence.

This recommendation follows the general practice of explicit verification and review in the [Codex workflow guide](https://academy.openai.com/public/clubs/work-users-ynjqu/resources/codex-for-everyday-work-webinar-resource-guide-2026-05-05) and [Claude Code practices](https://code.claude.com/docs/en/best-practices). The assignment of tools to roles is specific to this project.

## Team work packages

The team has four members and splits the work into four packages.

| Package | Scope | Assignment |
|---|---|---|
| A, quantization and channel | Hard, uniform and MI-optimal quantizers, threshold optimization, mutual information, LLR calibration and bit accounting | Member 3 |
| B, surface code | Surface-code simulation, PyMatching decoding, Monte Carlo over noise rate, distance and readout bits | Owner |
| C, exact decoding | Repetition-code simulation, exact trellis ML decoding against matching, split of quantization loss and decoder loss | Member 2 |
| D, classical LDPC | LDPC code over AWGN, BP decoding, BER and BLER under quantization and LLR calibration, min-sum as an extension | Member 4 |

Each package includes explaining its equations and reproducing one result. Repository setup and integration stay with the owner. Statistics, figures and the presentation are shared at the end.
