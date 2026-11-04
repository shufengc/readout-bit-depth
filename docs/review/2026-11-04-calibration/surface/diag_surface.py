"""Paired diagnostic of the uniform truncation confound on the surface code with matching.

Every arm decodes the same shots. Arms:
  cont   LLR 2y/sigma^2
  hard   one bin, fixed matching graph, weight from C.quantizer(sigma, 0)
  mi{b}  C.quantizer(sigma, b), 2^b bins of |y|, calibrated bin LLRs
  ur{b}  C.uniform_llr(y, sigma, b), rounded-probability weights, 2^(b-1)+1 bins
  uc{b}  same bins as ur{b}, calibrated bin LLRs from C.bin_llr
  us{b}  uniform |y| quantizer, 2^b bins, thresholds k*Delta, Delta maximizes C.quantized_mi
Usage: diag_surface.py repro | full
The prototype is imported read-only. Seeds start from 20261104.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize_scalar

PROTO = "/Users/shufengc/Desktop/ELEN6887/project/feasibility/readout-bit-depth"
sys.path.insert(0, PROTO)
import common as C  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261104
WORKERS = 5
CHUNK = 4000
P = 0.03

FULL_ARMS = ["cont", "hard", "mi1", "mi2", "mi3", "ur2", "ur3", "ur4", "ur6",
             "uc2", "uc3", "uc4", "uc6", "us1", "us2", "us3"]
REPRO_ARMS = ["cont", "hard", "mi1", "mi2", "mi3", "ur4", "ur6", "ur8"]


# ------------------------------------------------------------------ quantizer tables
def uc_thresholds(sigma, b):
    k = np.arange(2 ** (b - 1))
    q = (k + 0.5) * 2.0 ** -b
    return np.sort(0.5 * sigma ** 2 * np.log((1 - q) / q))


def us_delta(sigma, b):
    L = 2 ** b
    ks = np.arange(1, L)
    f = lambda D: -C.quantized_mi(sigma, D * ks)
    grid = np.linspace(1e-3, 3.0 / (L - 1) + 0.5, 3000)
    vals = np.array([f(D) for D in grid])
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
    return float(r.x)


def build_tables(sigma, arms):
    """Return {arm: descriptor} and {arm: metadata} for the given arm names."""
    desc, meta = {}, {}
    for a in arms:
        if a == "cont":
            desc[a] = ("cont",)
            meta[a] = {"bits": -1, "levels": -1, "mi": C.continuous_mi(sigma)}
        elif a == "hard":
            thr, wl, mi = C.quantizer(sigma, 0)
            desc[a] = ("hard", float(wl[0]))
            meta[a] = {"bits": 0, "levels": 1, "mi": mi, "llr": wl.tolist()}
        elif a.startswith("mi"):
            b = int(a[2:])
            thr, wl, mi = C.quantizer(sigma, b)
            desc[a] = ("table", thr, wl)
            meta[a] = {"bits": b, "levels": len(wl), "mi": mi, "thr": thr.tolist(), "llr": wl.tolist()}
        elif a.startswith("uc"):
            b = int(a[2:])
            thr = uc_thresholds(sigma, b)
            wl = C.bin_llr(sigma, thr)
            desc[a] = ("table", thr, wl)
            meta[a] = {"bits": b, "levels": len(wl), "mi": C.quantized_mi(sigma, thr),
                       "thr": thr.tolist(), "llr": wl.tolist()}
        elif a.startswith("us"):
            b = int(a[2:])
            D = us_delta(sigma, b)
            thr = D * np.arange(1, 2 ** b)
            wl = C.bin_llr(sigma, thr)
            desc[a] = ("table", thr, wl)
            meta[a] = {"bits": b, "levels": len(wl), "mi": C.quantized_mi(sigma, thr), "delta": D,
                       "thr": thr.tolist(), "llr": wl.tolist()}
        elif a.startswith("ur"):
            b = int(a[2:])
            thr = uc_thresholds(sigma, b)
            # the rounded-probability weight of each uc bin, innermost bin first
            step = 2.0 ** -b
            qlev = np.arange(2 ** (b - 1), -1, -1) * step
            qlev = np.where(qlev == 0, step / 4, qlev)
            desc[a] = ("ur", b)
            meta[a] = {"bits": b, "levels": 2 ** (b - 1) + 1, "mi": C.quantized_mi(sigma, thr),
                       "thr": thr.tolist(), "llr": np.log((1 - qlev) / qlev).tolist()}
        else:
            raise ValueError(a)
    return desc, meta


# ------------------------------------------------------------------ worker
def task(args):
    d, p, shots, seed, arms, desc = args
    HX, HZ, lz, lx = C.planar_code(d)
    mc, n = HZ.shape
    T = d
    H, F = C.spacetime(HZ, lz, T)
    sigma = C.sigma_for_flip(p)
    wdata = np.log((1 - p) / p)
    rng = np.random.default_rng(seed)
    _, y, _, det, truth = C.sample(rng, HZ, lz, T, p, sigma, shots)
    fails = np.zeros((shots, len(arms)), bool)
    for j, a in enumerate(arms):
        ds = desc[a]
        if ds[0] == "hard":
            pred = C.matching_fixed(H, F, wdata, ds[1], T, n, mc).decode_batch(det)[:, 0]
        else:
            if ds[0] == "cont":
                L = C.signed_llr(y, sigma, "cont")
            elif ds[0] == "table":
                L = C.signed_llr(y, sigma, 1, (ds[1], ds[2]))
            else:
                L = C.uniform_llr(y, sigma, ds[1])
            pred = C.matching_per_shot(H, F, wdata, np.abs(L).reshape(shots, -1), det)
        fails[:, j] = pred != truth
    return d, seed, fails


# ------------------------------------------------------------------ statistics
def stats(fails, arms):
    f = fails.astype(np.float64)
    n = f.shape[0]
    P_ = f.mean(0)
    both = (f.T @ f) / n
    out = {"n": n, "arms": {}}
    ic = arms.index("cont")
    S = P_[ic]
    for i, a in enumerate(arms):
        B = P_[i]
        se = np.sqrt(B * (1 - B) / n)
        dl = B - S
        dvar = B + S - 2 * both[i, ic] - dl ** 2
        R = B / S
        rvar = (B + R ** 2 * S - 2 * R * both[i, ic]) / S ** 2
        out["arms"][a] = {"p_l": B, "se": se, "fails": int(fails[:, i].sum()),
                          "ratio_to_cont": R, "ratio_se": float(np.sqrt(max(rvar, 0) / n)),
                          "diff_vs_cont": dl, "diff_se": float(np.sqrt(max(dvar, 0) / n))}
    return out


def pdiff(fails, arms, a, b):
    f = fails.astype(np.float64)
    n = f.shape[0]
    x = f[:, arms.index(a)] - f[:, arms.index(b)]
    return float(x.mean()), float(x.std() / np.sqrt(n))


def check_bins(sigma, desc, arms):
    """ur{b} and uc{b} must induce the same partition of |y|; us1 must equal mi1."""
    rng = np.random.default_rng([SEED, 99])
    y = (1 - 2 * (rng.random(400000) < 0.5)) + sigma * rng.standard_normal(400000)
    msgs = []
    for a in arms:
        if not a.startswith("ur"):
            continue
        b = int(a[2:])
        thr = uc_thresholds(sigma, b)
        idx = np.searchsorted(thr, np.abs(y))
        w = np.abs(C.uniform_llr(y, sigma, b))
        ok = True
        nb = 0
        for k in np.unique(idx):
            vals = np.unique(np.round(w[idx == k], 12))
            ok &= len(vals) == 1
            nb += 1
        msgs.append(f"ur{b}/uc{b} partition match {ok}, {nb} bins seen, expected {2 ** (b - 1) + 1}")
    if "us1" in desc and "mi1" in desc:
        msgs.append(f"us1 threshold {desc['us1'][1][0]:.6f} mi1 threshold {desc['mi1'][1][0]:.6f}")
    return msgs


# ------------------------------------------------------------------ runs
def run(mode):
    t0 = time.time()
    sigma = C.sigma_for_flip(P)
    if mode == "repro":
        arms, dlist, shots_d, tag = REPRO_ARMS, [7], {7: 40000}, 1
    else:
        arms, dlist, shots_d, tag = FULL_ARMS, [7, 5], {5: 120000, 7: 120000}, 2
    desc, meta = build_tables(sigma, arms)
    t_tab = time.time() - t0
    checks = check_bins(sigma, desc, arms)
    tasks = []
    for d in dlist:
        for c in range(shots_d[d] // CHUNK):
            tasks.append((d, P, CHUNK, [SEED, tag, d, c], arms, desc))
    with Pool(WORKERS) as pool:
        res = pool.map(task, tasks, chunksize=1)
    res.sort(key=lambda r: (r[0], r[1][3]))
    result = {"mode": mode, "p": P, "sigma": sigma, "seed": SEED, "tag": tag, "arms": arms,
              "meta": meta, "checks": checks, "table_seconds": t_tab, "cells": {}}
    for d in dlist:
        fails = np.concatenate([r[2] for r in res if r[0] == d], axis=0)
        np.savez_compressed(os.path.join(HERE, f"fails_{mode}_d{d}.npz"),
                            fails=np.packbits(fails, axis=0), shape=np.array(fails.shape), arms=np.array(arms))
        st = stats(fails, arms)
        pairs = {}
        if "mi2" in arms:
            for a in arms:
                pairs[f"{a}-mi2"] = pdiff(fails, arms, a, "mi2")
        for a in arms:
            if a.startswith("ur") and ("uc" + a[2:]) in arms:
                pairs[f"{a}-uc{a[2:]}"] = pdiff(fails, arms, a, "uc" + a[2:])
        st["pairs"] = pairs
        result["cells"][str(d)] = st
    result["seconds"] = time.time() - t0
    with open(os.path.join(HERE, f"result_{mode}.json"), "w") as fh:
        json.dump(result, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    report(result)


def report(r):
    print(f"mode {r['mode']}  p={r['p']}  sigma={r['sigma']:.5f}  seed [{r['seed']}, {r['tag']}, d, chunk]  "
          f"{r['seconds']:.0f} s")
    for m in r["checks"]:
        print("check:", m)
    print("arm    bits levels   MI        LLR table")
    for a in r["arms"]:
        mt = r["meta"][a]
        llr = " ".join(f"{v:.3f}" for v in mt.get("llr", []))
        extra = f" Delta={mt['delta']:.5f}" if "delta" in mt else ""
        print(f"{a:5s} {mt['bits']:4d} {mt['levels']:5d}  {mt['mi']:.5f}  [{llr}]{extra}")
    for d, st in r["cells"].items():
        print(f"\nd={d} shots={st['n']}")
        print("arm      P_L      se       ratio   r_se    P-P_cont   paired_se")
        for a in r["arms"]:
            s = st["arms"][a]
            print(f"{a:5s} {s['p_l']:.5f} {s['se']:.5f}  {s['ratio_to_cont']:.4f} {s['ratio_se']:.4f}  "
                  f"{s['diff_vs_cont']:+.5f} {s['diff_se']:.5f}")
        for k, (dv, se) in st["pairs"].items():
            print(f"  {k:10s} {dv:+.5f} +- {se:.5f}  ({dv / se if se > 0 else float('nan'):+.2f} se)")


if __name__ == "__main__":
    run(sys.argv[1])
