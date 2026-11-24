# Readout bit depth

This ELEN E6887 project studies how quantized readout changes decoding errors. It compares calibration, bin placement and decoder choice on surface codes, repetition memory and classical LDPC codes.

[Project overview](docs/project-overview.md) explains the question and the terms used in the results. [Surface results](docs/package-b-surface.md) give the completed accuracy-target comparison. [Repetition results](docs/package-c-repetition.md) separate readout and decoder loss.

## Files

| Path | Content |
|---|---|
| `feasibility/readout-bit-depth/` | Shared channel model, quantizers and prototype decoders |
| `experiments/surface_calibrated_grid.py` | Fixed-budget paired surface experiment |
| `experiments/report_surface_calibrated_grid.py` | Tables and figures from the saved surface grid |
| `experiments/decoder_gap.py` | Matching against exact repetition decoding |
| `experiments/repetition_calibrated_gap.py` | Calibrated repetition grid and paired loss analysis |
| `experiments/classical_ldpc/` | Classical code, channel and decoder implementation |
| `results/2026-11-23-surface-calibrated/` | Surface grid and source manifest |
| `results/2026-11-19-surface-distance-scaling/` | Earlier MI-optimal scan through code distance 11 |
| `results/decoder-gap/` | Paired matching and exact-decoder results |
| `results/repetition-calibrated-gap/` | Final-flip repetition results at readout noise 0.6 |
| `results/repetition-calibrated-gap-s05/`, `results/repetition-calibrated-gap-s07/` | Repetition results at readout noise 0.5 and 0.7 |
| `results/2026-11-23-ldpc-classical/` | LDPC results and figures |
| `results/2026-11-23-integration/manifest.json` | Source hashes, input and output hashes, environment and validation |
| `results/2026-11-24-integration/` | Repetition integration and current cross-system source record |
| `docs/package-b-surface.md` | Surface model and findings |
| `docs/package-d-ldpc.md` | Classical comparison and its limits |
| `docs/paired-uncertainty.md` | Ratio uncertainty and the statistical correction |
| `tests/` | Model, decoder, pairing and data-validation checks |

## Environment

Use Python 3.12 and the pinned dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
```

## Saved results

These commands rebuild outputs from saved counts. They do not run new Monte Carlo experiments.

```bash
python experiments/surface_calibrated_grid.py summarize --workers 8
python experiments/report_surface_calibrated_grid.py
python experiments/surface_distance_scaling.py analyze
python experiments/decoder_gap.py analyze
python experiments/decompose_gap.py
python experiments/repetition_calibrated_gap.py analyze --sigma 0.5
python experiments/repetition_calibrated_gap.py analyze --sigma 0.6
python experiments/repetition_calibrated_gap.py analyze --sigma 0.7
python experiments/repetition_calibrated_gap.py compare
python experiments/ldpc_bit_depth.py --backend A --analyze-only
python experiments/ldpc_length_scan.py analyze
python experiments/surface_equivalent_noise.py
python experiments/ldpc_figures.py
```

The LDPC summary command requires the shared readout backend used by the saved E1 runs. Missing files cause an error in analysis-only mode.

The cross-system contrast figure requires the completed surface anchor and the final-flip repetition input. Its export records the source hashes and paired differences.

## New simulations

The surface grid uses 400,000 paired shots per cell. Its pilot records the environment, source hashes and runtime projection. Use a separate output directory to preserve the saved experiment.

```bash
python experiments/surface_calibrated_grid.py pilot --out results/new-surface-run --workers 8
python experiments/surface_calibrated_grid.py run --out results/new-surface-run --workers 8
python experiments/report_surface_calibrated_grid.py --out results/new-surface-run
```

A resumed run uses the declared environment and seeds. Summary and report commands validate saved cell identities and count tables. Completed chunks are reused once. Each cell includes a data-flip layer before the perfect final syndrome.

The earlier prototype and the original-round results remain in the repository for comparison. Their absolute error rates use different round conventions.

## Interpretation

A readout meets the surface accuracy target when its paired 95 percent ratio interval lies at or below 1.05. Intervals crossing the target remain unresolved.

The LDPC SNR conversion uses approximate intervals at the observed sample sizes. The length scan also changes code matrices. These limits are described with the package results.
