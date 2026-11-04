# Readout bit depth

Final project for ELEN E6887, Classical and Quantum Error Correction Codes, Fall 2026. The project measures how many bits of analog syndrome readout a decoder needs. Codes are the surface code under phenomenological noise, decoded by matching, and the repetition-code memory, decoded by matching and by an exact trellis decoder.

## Layout

| Path | Content |
|---|---|
| `feasibility/readout-bit-depth/` | The prototype as run on 2026-11-02, with its saved results and 84 passing checks. This commit is the baseline, and later changes are measured against it |
| `docs/review/2026-11-04-calibration/` | Review of the uniform truncation baseline against arXiv 2411.16228, with paired diagnostics |
| `docs/spec-m1-baseline.md` | Milestone 1: audit, packaging, tests and reproduction of the baseline |
| `docs/spec-m2-comparison.md` | Milestone 2: calibrated comparison of quantizers at equal storage |
| `PLAN.md` | Research question, experiment sequence, repository layout and work packages |
| `requirements.txt` | Pinned Python packages |

## Environment

Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Baseline run

`run.sh` still names the interpreter by an absolute path. Milestone 1 replaces it. Until then, run the steps directly from the prototype folder, about ten minutes on a 12-core laptop. The run writes over the saved results in place, so `git diff` shows any change:

```bash
cd feasibility/readout-bit-depth
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
for s in surface repetition classical selfcheck; do ../../.venv/bin/python -I -B $s.py; done
../../.venv/bin/python -I -B report.py
```

## Status

| Milestone | State |
|---|---|
| Baseline prototype | Done |
| Calibration review | Done. The prototype's uniform baseline is weaker than the released one, and the headline is restated in `PLAN.md` |
| Milestone 1, audit and packaging | Specified |
| Milestone 2, calibrated comparison | Specified |
| Milestone 3, readout with T1 decay | Planned |
| Report and slides | Planned |
