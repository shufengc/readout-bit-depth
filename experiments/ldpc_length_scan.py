"""Classical counterpart of package B's distance scan.

Question: on a (3,6)-regular LDPC code decoded with BP, does the penalty of a
quantized readout, measured as BLER(arm) / BLER(continuous) at a fixed
channel, grow with block length the way B's surface-code ratio grows with d?
And is the penalty in dB of channel SNR constant in n?

All arms (A's mi1, mi2, mi3 and continuous; B's naming: reliability bits)
decode the same noise. Two Eb/N0 points per code give the local slope of
ln BLER(cont) per dB, which converts a ratio into an equivalent SNR loss:

    loss_dB = ln(ratio) / ( -d ln BLER_cont / d Eb/N0 )

    python experiments/ldpc_length_scan.py          run and analyze
    python experiments/ldpc_length_scan.py analyze  rebuild length_scan.csv from the raw counts
"""
import time
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "feasibility", "readout-bit-depth"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
H_HW4 = os.path.join(ROOT, "feasibility", "readout-bit-depth", "parity-check.csv")
RESULTS = os.path.join(ROOT, "results", "2026-11-23-ldpc-classical")

from multiprocessing import Pool

import numpy as np
import pandas as pd

import readout_quantization as RQ
from classical_ldpc import channel as ch
from classical_ldpc import codes as lc
from classical_ldpc.decoders import LDPCDecoder

NS = [150, 300, 600, 1200, 2400]
EBN0 = [1.75, 2.0]
ARMS = ["mi1", "mi2", "mi3", "cont"]
TARGET_CONT_ERRORS = 400
MAX_BITS = 6.0e7          # frames * n cap per (n, Eb/N0) cell
OUT = RESULTS


def code_for(n):
    if n == 600:
        return lc.load_H(H_HW4), "HW4"
    path = os.path.join(OUT, "codes", f"H_peg_{n}.csv")  # HW4 format: column indices per check
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # first seed whose PEG code has girth >= 6 and full rank
        seed = 0
        while True:
            seed += 1
            H = lc.peg_regular(n, 3, 6, seed=seed)
            if lc.girth(H) >= 6 and lc.gf2_rank(H) == H.shape[0]:
                break
        np.savetxt(path, np.array([np.flatnonzero(r) for r in H]), fmt="%d", delimiter=",")
    return lc.load_H(path), "PEG"


def cell(args):
    n, e = args
    H, src = code_for(n)
    dec = LDPCDecoder(H)
    sigma = ch.sigma_from_ebn0(e, 0.5)
    ro = {k: RQ.build_readout(float(sigma), k) for k in ARMS}
    rng = np.random.default_rng([20261123, n, int(round(100 * e))])
    batch = max(200, int(400000 // n))
    F = {k: [] for k in ARMS}
    frames = 0
    t0 = time.time()
    while frames * n < MAX_BITS:
        y = 1.0 + sigma * rng.standard_normal((batch, n))
        for k in ARMS:
            b, _, _ = dec.decode(ro[k].signed_llr(y), algo="spa")
            F[k].append(b.any(axis=1))
        frames += batch
        if sum(f.sum() for f in F["cont"]) >= TARGET_CONT_ERRORS:
            break
    F = {k: np.concatenate(v) for k, v in F.items()}
    rows = []
    fc = F["cont"]
    for k in ARMS:
        f = F[k]
        nf = len(f)
        p, pc = f.mean(), fc.mean()
        ratio = p / pc if pc > 0 else np.nan
        # paired delta-method SE of the ratio
        a = int((f & ~fc).sum()); b_ = int((~f & fc).sum())
        var = ((a + b_) / nf - (p - pc) ** 2) / nf
        se = np.sqrt(var) / pc if pc > 0 else np.nan
        rows.append(dict(n=n, code=src, girth=lc.girth(H) if k == "cont" else None, ebn0_db=e,
                         frames=nf, arm=k,
                         reliability_bits=(None if k == "cont" else int(k[2:])),
                         failures=int(f.sum()), bler=p, ratio_to_cont=ratio, ratio_se=se,
                         seconds=time.time() - t0))
    print(f"n={n} Eb/N0={e} frames={frames} cont errors={int(fc.sum())} {time.time() - t0:.0f}s", flush=True)
    return rows


def analyze(df):
    """Equivalent dB loss per arm and n, using the local slope of BLER_cont."""
    out = []
    for n, g in df.groupby("n"):
        c = g[g.arm == "cont"].sort_values("ebn0_db")
        e0, e1 = c.ebn0_db.values
        slope = -(np.log(c.bler.values[1]) - np.log(c.bler.values[0])) / (e1 - e0)  # nats per dB
        for k in ARMS[:-1]:
            r = g[g.arm == k].sort_values("ebn0_db")
            # geometric-mean Eb/N0 point: average the two ln ratios
            lr = np.log(r.ratio_to_cont.values)
            lr_se = r.ratio_se.values / r.ratio_to_cont.values
            w = 1 / lr_se ** 2
            lrm = np.sum(w * lr) / np.sum(w)
            lrm_se = 1 / np.sqrt(np.sum(w))
            out.append(dict(n=n, arm=k, reliability_bits=int(k[2:]), stored_bits=int(k[2:]) + 1,
                            ln_ratio=lrm, ln_ratio_se=lrm_se,
                            ratio_at_1p75dB=r.ratio_to_cont.values[0],
                            ratio_at_2p0dB=r.ratio_to_cont.values[1],
                            bler_cont_slope_nats_per_db=slope,
                            equivalent_loss_db=lrm / slope, equivalent_loss_db_se=lrm_se / slope))
    return pd.DataFrame(out)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    raw_path = os.path.join(OUT, "length_scan_raw.csv")
    if "analyze" not in sys.argv:
        jobs = [(n, e) for n in NS[::-1] for e in EBN0]  # big codes first
        with Pool(os.cpu_count()) as p:
            rows = sum(p.map(cell, jobs, chunksize=1), [])
        pd.DataFrame(rows).to_csv(raw_path, index=False)
    df = pd.read_csv(raw_path)
    a = analyze(df)
    a.to_csv(os.path.join(OUT, "length_scan.csv"), index=False)
    print(a.round(4).to_string())
