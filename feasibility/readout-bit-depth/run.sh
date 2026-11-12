#!/bin/sh
# Readout bit depth feasibility test. Runs every step and writes results.txt, results.json, figure.png.
# PY names the interpreter, default python. RBD_WORKERS, RBD_OUT, RBD_RESULTS and RBD_FINAL_FLIP are
# read by common.py. RBD_SURFACE_WORKERS overrides the worker count of surface.py, whose d = 11
# threshold chunks take about 1 GB each.
set -eu
cd "$(dirname "$0")"
PY=${PY:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
start=$(date +%s)
mkdir -p "${RBD_OUT:-out}" "${RBD_RESULTS:-.}"
RBD_WORKERS=${RBD_SURFACE_WORKERS:-${RBD_WORKERS:-11}} "$PY" -I -B surface.py
"$PY" -I -B repetition.py
"$PY" -I -B classical.py
status=0
"$PY" -I -B selfcheck.py || status=$?
"$PY" -I -B report.py "$start"
echo "run.sh: $(( $(date +%s) - start )) s, selfcheck exit status $status"
exit $status
