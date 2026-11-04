#!/bin/sh
# Readout bit depth feasibility test. Runs every step and writes results.txt, results.json, figure.png.
set -eu
cd "$(dirname "$0")"
PY=/Users/shufengc/Desktop/ELEN6887/project/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
start=$(date +%s)
mkdir -p out
"$PY" -I -B surface.py
"$PY" -I -B repetition.py
"$PY" -I -B classical.py
status=0
"$PY" -I -B selfcheck.py || status=$?
"$PY" -I -B report.py "$start"
echo "run.sh: $(( $(date +%s) - start )) s, selfcheck exit status $status"
exit $status
