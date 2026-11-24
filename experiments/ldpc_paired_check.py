"""Paired comparison of LLR / decoder variants on the SAME noise samples.

Curve interpolation on a 0.25 dB grid can shift a crossing by a few
hundredths of a dB. This script compares variants at one Eb/N0 on identical
frames, so the difference in block errors is measured directly
(discordant-pair count, McNemar-style standard error).

    python experiments/ldpc_paired_check.py  -> results/2026-11-23-ldpc-classical/paired_check.csv
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "feasibility", "readout-bit-depth"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
H_HW4 = os.path.join(ROOT, "feasibility", "readout-bit-depth", "parity-check.csv")
RESULTS = os.path.join(ROOT, "results", "2026-11-23-ldpc-classical")
import numpy as np
import pandas as pd
from classical_ldpc import channel as ch
from classical_ldpc import codes as lc
from classical_ldpc import sim
from classical_ldpc.decoders import LDPCDecoder

H = lc.load_H(H_HW4)
dec = LDPCDecoder(H)
EBN0 = 2.5
N_FRAMES = 30000
BATCH = 2000

variants = {
    "3b exact | spa": dict(n_bits=3, method="mi_opt", llr_mode="exact", decoder="spa"),
    "3b bin-centre y | spa": dict(n_bits=3, method="mi_opt", llr_mode="midpoint", decoder="spa"),
    "3b fixed ADC @2.5dB | spa": dict(n_bits=3, method="mi_opt", llr_mode="fixed_design", design_db=2.5, decoder="spa"),
    "3b exact, SNR-2dB | spa": dict(n_bits=3, method="mi_opt", llr_mode="mismatch", mismatch_db=-2.0, decoder="spa"),
    "3b uniform_y exact | spa": dict(n_bits=3, method="uniform_y", llr_mode="exact", decoder="spa"),
    "3b exact | nms": dict(n_bits=3, method="mi_opt", llr_mode="exact", decoder="nms"),
}
ref = "3b exact | spa"
sigma = ch.sigma_from_ebn0(EBN0, sim.RATE)
fns = {k: sim.make_llr_fn(v, sigma) for k, v in variants.items()}
rng = np.random.default_rng(2026)
fail = {k: [] for k in variants}
for _ in range(N_FRAMES // BATCH):
    y = 1.0 + sigma * rng.standard_normal((BATCH, dec.n))
    for k, v in variants.items():
        b, _, _ = dec.decode(fns[k](y), algo=v["decoder"])
        fail[k].append(b.any(axis=1))
fail = {k: np.concatenate(v) for k, v in fail.items()}
rows = []
for k, f in fail.items():
    r = fail[ref]
    a = int((f & ~r).sum())   # variant fails, reference succeeds
    b = int((~f & r).sum())   # variant succeeds, reference fails
    diff = (a - b) / N_FRAMES
    se = np.sqrt(a + b) / N_FRAMES
    rows.append(dict(variant=k, ebn0_db=EBN0, frames=N_FRAMES, bler=f.mean(),
                     bler_minus_ref=diff, se=se, z=diff / se if se > 0 else 0.0,
                     only_variant_fails=a, only_ref_fails=b))
df = pd.DataFrame(rows)
os.makedirs(RESULTS, exist_ok=True)
df.to_csv(os.path.join(RESULTS, "paired_check.csv"), index=False)
print(df.to_string())
