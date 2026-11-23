"""Run all of member D's experiments and write CSVs to results/.

    python experiments/ldpc_bit_depth.py --backend A        (the saved run)
    python experiments/ldpc_bit_depth.py --H <npy> --out <dir>  (another code)

E1  bit depth x quantizer      (SPA, exact bin LLRs)
E2  LLR calibration            (exact / midpoint / mismatched SNR / fixed ADC design / scaled)
E3  decoder algorithm          (SPA, min-sum, normalized and offset min-sum)

Each config's sweep is cached in <out>/raw/, so an interrupted run resumes.
E1 with --backend A uses member A's readout tables; E2 and E3 use this
package's own quantizer, whose MI-optimal weights agree with A's to 1e-6.
"""
import argparse
import json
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

from classical_ldpc import channel as ch
from classical_ldpc import codes as lc
from classical_ldpc import sim

OUT = RESULTS
RAW = os.path.join(OUT, "raw")


def set_out(path):
    global OUT, RAW
    OUT = path
    RAW = os.path.join(OUT, "raw")


def e1_configs(backend=None):
    extra = {} if backend is None else dict(backend=backend)
    cfgs = [dict(exp="E1", n_bits=1, method="hard", **extra),
            dict(exp="E1", n_bits=None, method="continuous", **extra)]
    for b in (2, 3, 4):
        for m in ("mi_opt", "uniform_y", "uniform_p"):
            cfgs.append(dict(exp="E1", n_bits=b, method=m, **extra))
    if backend == "A":
        # member A's calibration decomposition at 3 stored bits
        for m in ("legacy_round", "legacy_calib", "released_round"):
            cfgs.append(dict(exp="E1", n_bits=3, method=m, **extra))
    return cfgs


def e2_configs():
    cfgs = []
    for dec in ("spa", "nms"):
        for b, m in ((3, "mi_opt"), (2, "mi_opt")):
            base = dict(exp="E2", n_bits=b, method=m, decoder=dec)
            cfgs += [dict(base, llr_mode="exact"),
                     dict(base, llr_mode="midpoint"),
                     dict(base, llr_mode="mismatch", mismatch_db=-2.0),
                     dict(base, llr_mode="mismatch", mismatch_db=+2.0),
                     dict(base, llr_mode="fixed_design", design_db=2.5)]
        base = dict(exp="E2", n_bits=None, method="continuous", decoder=dec)
        cfgs += [dict(base, llr_mode="exact"),
                 dict(base, llr_mode="scaled", llr_scale=0.5),
                 dict(base, llr_mode="scaled", llr_scale=2.0)]
    return cfgs


def e3_configs():
    cfgs = []
    for dec in ("spa", "ms", "nms", "oms"):
        cfgs += [dict(exp="E3", n_bits=1, method="hard", decoder=dec),
                 dict(exp="E3", n_bits=3, method="mi_opt", decoder=dec),
                 dict(exp="E3", n_bits=None, method="continuous", decoder=dec)]
    return cfgs


def start_db(cfg):
    """Begin each sweep about 1 dB above the quantized channel's Shannon limit."""
    m = cfg["method"] if cfg["n_bits"] not in (None, 1) else "mi_opt"
    if m not in ch.METHODS:
        m = "uniform_p"
    lim = ch.shannon_limit_db(sim.RATE, cfg["n_bits"], m)
    return np.floor((lim + 1.0) / 0.25) * 0.25


def job(args):
    cfg, H_path, kw = args
    name = sim.cfg_name(cfg)
    fn = os.path.join(RAW, cfg["exp"] + "_" + name.replace("|", "_").replace("+", "p") + ".csv")
    if os.path.exists(fn):
        return fn
    H = lc.load_H(H_path)
    s = start_db(cfg)
    rows = sim.sweep(H, cfg, np.arange(s, s + 5.01, 0.25), **kw)
    pd.DataFrame(rows).to_csv(fn, index=False)
    print("done", name, flush=True)
    return fn


def summarize(df):
    out = []
    for (exp, name), g in df.groupby(["exp", "config"], sort=False):
        g = g.sort_values("ebn0_db")
        mid, lo, hi = sim.ebn0_at_bler(g.ebn0_db, g.bler, g.frames)
        r = g.iloc[0]
        nb = r["n_bits"]
        nb = None if pd.isna(nb) else int(nb)
        meth = r["method"] if nb not in (None, 1) else "mi_opt"
        if r.get("backend") == "A":
            from classical_ldpc import readout_a as quantizer_a
            f = lambda e: quantizer_a.design_quantizer(ch.sigma_from_ebn0(e, sim.RATE), nb, meth).mutual_info() - sim.RATE
            from scipy.optimize import brentq
            lim = brentq(f, -3, 10, xtol=1e-6)
        else:
            lim = ch.shannon_limit_db(sim.RATE, nb, meth)
        out.append(dict(exp=exp, config=name,
                        quantizer=r["method"], n_bits_total=("inf" if nb is None else nb),
                        llr_mode=r.get("llr_mode", "exact") if isinstance(r.get("llr_mode"), str) else "exact",
                        decoder=r.get("decoder", "spa") if isinstance(r.get("decoder"), str) else "spa",
                        ebn0_at_1e2=mid, ci_lo=lo, ci_hi=hi,
                        shannon_limit_db=lim, gap_to_limit_db=mid - lim))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", default=H_HW4)
    ap.add_argument("--quick", action="store_true", help="E1 only, fewer frames")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--backend", default=None, help="'A' = use member A's quantizer for E1")
    ap.add_argument("--analyze-only", action="store_true", help="Require saved raw files and rebuild summaries without simulations")
    ap.add_argument("--out", default=RESULTS)
    a = ap.parse_args()
    set_out(a.out)
    os.makedirs(RAW, exist_ok=True)

    kw = dict(target_errors=150, max_frames=60000)
    cfgs = e1_configs(a.backend)
    if not a.quick:
        cfgs += e2_configs() + e3_configs()
    else:
        kw = dict(target_errors=50, max_frames=10000)
    # E2/E3 reference rows ("exact", "spa") use the same seed as the E1 row of
    # the same config, so they reproduce it exactly (a determinism check)
    if a.analyze_only:
        files = [os.path.join(RAW, c['exp'] + '_' + sim.cfg_name(c).replace('|', '_').replace('+', 'p') + '.csv')
                 for c in cfgs]
        missing = [f for f in files if not os.path.exists(f)]
        if missing:
            ap.error('Missing saved inputs; select the recorded backend. First missing file: ' + missing[0])
    else:
        with Pool(a.workers, initializer=set_out, initargs=(a.out,)) as p:
            files = p.map(job, [(c, a.H, kw) for c in cfgs], chunksize=1)

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(os.path.join(OUT, "bler_curves.csv"), index=False)
    s = summarize(df)
    s.to_csv(os.path.join(OUT, "summary_ebn0_at_1e-2.csv"), index=False)

    # soft-gain recovery on E1 (SPA, exact LLR), in dB
    e1 = s[s.exp == "E1"].set_index("config")
    e_hard = e1.loc[e1.quantizer == "hard", "ebn0_at_1e2"].iloc[0]
    e_cont = e1.loc[e1.quantizer == "continuous", "ebn0_at_1e2"].iloc[0]
    rec = []
    for _, r in e1.iterrows():
        rec.append(dict(system="classical_LDPC_600_300", quantizer=r.quantizer,
                        n_bits_total=r.n_bits_total, metric="ebn0_db_at_bler_1e-2",
                        value=r["ebn0_at_1e2"],
                        soft_gain_recovered=(e_hard - r["ebn0_at_1e2"]) / (e_hard - e_cont)))
    pd.DataFrame(rec).to_csv(os.path.join(OUT, "classical_soft_gain.csv"), index=False)
    with open(os.path.join(OUT, "run_info.json"), "w") as f:
        json.dump(dict(H=os.path.relpath(a.H, ROOT), rate=sim.RATE, target_bler=sim.TARGET_BLER, **kw,
                       max_iter=50, codeword="all-zero"), f, indent=2)
    print(s.to_string())


if __name__ == "__main__":
    main()
