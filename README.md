# Readout bit depth

Final project for ELEN E6887, Classical and Quantum Error Correction Codes, Fall 2026. The project measures how many bits of analog syndrome readout a decoder needs. Codes are the surface code under phenomenological noise, decoded by matching, and the repetition-code memory, decoded by matching and by an exact trellis decoder.

## Layout

| Path | Content |
|---|---|
| `feasibility/readout-bit-depth/` | The prototype as run on 2026-11-02, with its saved results and 84 passing checks. The code now takes the round convention, output folders and worker count from environment variables, and its defaults reproduce the saved results |
| `experiments/distance_scaling.py` | Repetition memory with exact ML at d = 3 to 11: MI-optimal and Bhattacharyya-optimal quantizers and a scan of the 1-bit threshold |
| `experiments/surface_distance_scaling.py` | Surface code with matching at d = 5 to 11: MI-optimal quantizers with 1 to 4 reliability bits against continuous readout |
| `experiments/calibrated_readout.py` | Paired comparison of calibrated quantizers at a selected bit depth and noise setting |
| `experiments/compare_results.py` | Compares two `results.json` files, number by number or by headline quantities |
| `tests/` | Round convention, readout calibration and surface scan tests, `pytest` from the repository root |
| `results/2026-11-12-baseline-repro/` | The 2026-11-02 baseline rerun on Linux, with the comparison against the saved numbers |
| `results/2026-11-12-final-flip/` | The full pipeline with a flip layer before the perfect final round, with the comparison against the baseline |
| `results/2026-11-12-distance-scaling/` | Output of `experiments/distance_scaling.py` |
| `results/2026-11-19-surface-distance-scaling/` | Output of `experiments/surface_distance_scaling.py`, with `ratios.csv` for plots across codes |
| `docs/results-2026-11-12.md` | What the three runs of 2026-11-12 show |
| `docs/package-b-surface.md` | Package B: the surface code pieces, the distance scan of 2026-11-19 and its findings |
| `docs/review/2026-11-04-calibration/` | Review of the uniform truncation baseline against arXiv 2411.16228, with paired diagnostics |
| `docs/spec-m1-baseline.md` | Milestone 1: audit, packaging, tests and reproduction of the baseline |
| `docs/spec-m2-comparison.md` | Milestone 2: calibrated comparison of quantizers at equal storage |
| `docs/member-a-readout.md` | Shared Gaussian readout tables, validation and handoff to the decoder experiments |
| `experiments/classical_ldpc/` | Package D library: LDPC codes, BI-AWGN quantizers, batched BP decoders, sweeps |
| `experiments/ldpc_bit_depth.py` | LDPC (600, 300) with BP: Eb/N0 at BLER 1e-2 against stored bits, LLR calibration variants and decoder algorithms |
| `experiments/ldpc_paired_decomposition.py` | Package A's quantizer arms and contrasts on the LDPC code, paired frames |
| `experiments/ldpc_length_scan.py` | LDPC block lengths 150 to 2400: ratio to continuous readout and equivalent SNR loss |
| `experiments/surface_equivalent_noise.py` | Package B's distance slopes read as an equivalent increase of physical noise |
| `experiments/ldpc_paired_check.py`, `experiments/ldpc_figures.py` | Paired re-check of small LLR effects; package D figures |
| `docs/package-d-ldpc.md` | Package D: the classical LDPC counterpart, its decomposition and block-length scan, and findings |
| `results/2026-11-23-ldpc-classical/` | Package D outputs: sweeps, paired decompositions, block-length scan, PEG matrices and figures |
| `PLAN.md` | Research question, experiment sequence, repository layout and work packages |
| `requirements.txt` | Pinned Python packages |

## Environment

Python 3.12.

```bash
conda create -n rbd python=3.12 -y
conda run -n rbd pip install -r requirements.txt
```

## Runs

`run.sh` runs the prototype pipeline. `PY` names the interpreter. `RBD_FINAL_FLIP=1` adds the flip layer before the perfect final round, `RBD_OUT` and `RBD_RESULTS` set the output folders, and `RBD_WORKERS` the worker count. Each `surface.py` worker needs about 1 GB at d = 11, so `RBD_SURFACE_WORKERS` sets a smaller pool for that step. Without the output variables the run writes over the saved baseline, so `git diff` shows any change.

```bash
PY=$(conda run -n rbd which python) RBD_WORKERS=16 RBD_SURFACE_WORKERS=5 \
  sh feasibility/readout-bit-depth/run.sh

D=$PWD/results/2026-11-12-final-flip
PY=$(conda run -n rbd which python) RBD_FINAL_FLIP=1 RBD_OUT=$D/out RBD_RESULTS=$D \
  RBD_WORKERS=16 RBD_SURFACE_WORKERS=5 sh feasibility/readout-bit-depth/run.sh

RBD_WORKERS=16 conda run -n rbd python experiments/distance_scaling.py run
conda run -n rbd python experiments/distance_scaling.py analyze
conda run -n rbd python -m pytest tests
```

The pipeline takes about 25 minutes on a 20-thread WSL machine with 8 GB. The distance scan takes about an hour with 10 workers.

## Status

| Milestone | State |
|---|---|
| Baseline prototype | Done |
| Calibration review | Done. The prototype's uniform baseline is weaker than the released one, and the headline is restated in `PLAN.md` |
| Baseline reproduction on Linux | Done, 2026-11-12. Every surface and repetition failure count is identical |
| Round convention | Done, 2026-11-12. Ratios to continuous readout are unchanged within errors |
| Distance scan, MI against Bhattacharyya | Done, 2026-11-12 |
| Distance scan on the surface code | Saved. Under the paired 95 percent interval rule, two reliability bits meet the 5 percent target at d = 5, remain unresolved at d = 7, and exceed it at d = 9 and 11 |
| Milestone 1, audit and packaging | Specified. The run script, output folders and round convention tests are in place |
| Milestone 2, calibrated comparison | Specified |
| Milestone 3, readout with T1 decay | Planned |
| Report and slides | Planned |
