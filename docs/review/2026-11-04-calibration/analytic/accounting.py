"""Analytic accounting of every readout arm: levels, quantized MI, GMI of the rounded-probability
weights, weight miscalibration, and a Monte Carlo check of bin probabilities. No decoding."""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, '/Users/shufengc/Desktop/ELEN6887/project/feasibility/readout-bit-depth')
import common as C  # noqa: E402

OUTDIR = os.path.dirname(os.path.abspath(__file__))
SEED = 77104


def mi_thr(sigma, b):
    thr, llr, mi = C.quantizer(sigma, b)
    return np.asarray(thr, float), np.asarray(llr, float)


def uc_thr(sigma, b):
    k = np.arange(2 ** (b - 1))
    qk = (k + 0.5) * 2.0 ** -b
    t = (sigma ** 2 / 2) * np.log((1 - qk) / qk)
    return np.sort(t)


def ur_stored_abs(sigma, b, thr):
    """Stored |LLR| per bin of the uc partition, evaluated through common.uniform_llr at a point
    inside each bin. Also checks that uniform_llr is constant within each bin on a dense grid."""
    edges = np.concatenate([[0.0], thr, [thr[-1] + 10 * sigma + 10]])
    stored = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        pts = lo + (hi - lo) * np.array([1e-6, 0.25, 0.5, 0.75, 1 - 1e-6])
        v = np.abs(C.uniform_llr(pts, sigma, b))
        assert np.ptp(v) < 1e-12, (b, lo, hi, v)
        stored.append(v[2])
    return np.array(stored)


def us_thr(sigma, b):
    L = 2 ** b
    f = lambda D: -C.quantized_mi(sigma, D * np.arange(1, L))
    grid = np.geomspace(1e-4, (1 + 8 * sigma) / max(L - 1, 1) * 3, 6000)
    vals = np.array([f(D) for D in grid])
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    D = r.x if r.fun <= vals[i] else grid[i]
    return D * np.arange(1, L), D


def gmi(sigma, thr, absw):
    """max_s>=0 of E[1 - log2(1 + exp(-s w x))], x = +1 sent, w = +|w_k| when the sign is correct
    and -|w_k| when flipped. Returns (GMI at s*, s*, GMI at s=1)."""
    pc, pf = C.bin_probs(sigma, thr)
    absw = np.asarray(absw, float)

    def g(s):
        return float(np.sum(pc * (1 - np.logaddexp(0, -s * absw) / np.log(2)))
                     + np.sum(pf * (1 - np.logaddexp(0, s * absw) / np.log(2))))
    grid = np.linspace(0, 6, 6001)
    vals = np.array([g(s) for s in grid])
    i = int(np.argmax(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    r = minimize_scalar(lambda s: -g(s), bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    s_star = r.x if -r.fun >= vals[i] else grid[i]
    return g(s_star), float(s_star), g(1.0)


def nlevels(sigma, thr, absw):
    pc, pf = C.bin_probs(sigma, thr)
    used = (pc + pf) > 0
    return int(len(np.unique(np.round(np.asarray(absw)[used], 10))))


def settings():
    out = []
    for p in (0.025, 0.03, 0.035):
        out.append((f"surface p={p}", float(C.sigma_for_flip(p))))
    out.append(("repetition sigma=0.6", 0.6))
    return out


def run():
    rows, conts, extras = [], {}, {}
    for name, sigma in settings():
        conts[name] = C.continuous_mi(sigma)
        arms = {}
        thr, llr, _ = C.quantizer(sigma, 0)
        arms["hard"] = (np.asarray(thr, float), np.abs(llr), None)
        for b in range(1, 5):
            t, l = mi_thr(sigma, b)
            arms[f"mi{b}"] = (t, np.abs(l), None)
        for b in range(1, 9):
            t = uc_thr(sigma, b)
            cal = np.abs(C.bin_llr(sigma, t))
            sto = ur_stored_abs(sigma, b, t)
            arms[f"ur{b}"] = (t, sto, cal)
            arms[f"uc{b}"] = (t, cal, None)
        for b in range(1, 5):
            t, D = us_thr(sigma, b)
            arms[f"us{b}"] = (t, np.abs(C.bin_llr(sigma, t)), D)
        for arm, (t, w, aux) in arms.items():
            pc, pf = C.bin_probs(sigma, t)
            P = pc + pf
            row = {"setting": name, "arm": arm, "sigma": sigma,
                   "bits": 0 if arm == "hard" else int(arm[2:]),
                   "bins": int(len(t) + 1),
                   "levels": nlevels(sigma, t, w),
                   "mi": C.quantized_mi(sigma, t)}
            g, s_star, g1 = gmi(sigma, t, w)
            row.update(gmi_opt=g, s_star=s_star, gmi_s1=g1)
            if arm.startswith("ur"):
                cal = aux
                dif = np.abs(w - cal)
                j = int(np.argmax(P))
                row.update(max_abs_dw=float(dif.max()),
                           mean_abs_dw=float(np.sum(P * dif)),
                           max_P_abs_dw=float(np.max(P * dif)),
                           top_bin=j, top_bin_P=float(P[j]),
                           top_bin_stored=float(w[j]), top_bin_cal=float(cal[j]),
                           zero_bin_P=float(P[0]), zero_bin_stored=float(w[0]), zero_bin_cal=float(cal[0]),
                           outer_bin_P=float(P[-1]), outer_bin_stored=float(w[-1]), outer_bin_cal=float(cal[-1]))
            if arm.startswith("us"):
                row["Delta"] = float(aux)
            row["thr"] = [float(x) for x in t]
            row["abs_llr"] = [float(x) for x in w]
            rows.append(row)
    return rows, conts


def mc_check(rows):
    sigma = float(C.sigma_for_flip(0.03))
    rng = np.random.default_rng(SEED)
    N = 10 ** 7
    y = 1 + sigma * rng.standard_normal(N)
    out = {}
    for arm in ("uc4", "mi2"):
        r = next(x for x in rows if x["setting"] == "surface p=0.03" and x["arm"] == arm)
        thr = np.array(r["thr"])
        pc, pf = C.bin_probs(sigma, thr)
        k = np.searchsorted(thr, np.abs(y))
        nb = len(thr) + 1
        cc = np.bincount(k[y > 0], minlength=nb) / N
        cf = np.bincount(k[y < 0], minlength=nb) / N
        ex = np.concatenate([pc, pf])
        mc = np.concatenate([cc, cf])
        rel = np.abs(mc - ex) / ex
        z = (mc - ex) / np.sqrt(ex * (1 - ex) / N)
        # pipeline check: common.signed_llr with the arm's table returns the table entry of each bin
        wl = C.bin_llr(sigma, thr)
        L = C.signed_llr(y[:200000], sigma, 0, (thr, wl))
        ok = np.allclose(np.abs(L), wl[np.searchsorted(thr, np.abs(y[:200000]))])
        out[arm] = {"max_rel_err": float(rel.max()), "argmax": int(rel.argmax()),
                    "exact_at_argmax": float(ex[rel.argmax()]), "max_abs_z": float(np.abs(z).max()),
                    "min_bin_prob": float(ex.min()), "n_cells": int(len(ex)), "signed_llr_ok": bool(ok),
                    "sum_exact": float(ex.sum())}
    return out


if __name__ == "__main__":
    rows, conts = run()
    mc = mc_check(rows)
    with open(os.path.join(OUTDIR, "accounting.json"), "w") as fh:
        json.dump({"rows": rows, "continuous_mi": conts, "mc": mc, "seed": SEED}, fh, indent=1)
    for name in conts:
        print(f"\n== {name}  sigma={next(r['sigma'] for r in rows if r['setting']==name):.6f}  "
              f"continuous MI={conts[name]:.6f}")
        print(f"{'arm':5s} {'bins':>4s} {'lev':>4s} {'MI':>9s} {'GMI*':>9s} {'s*':>6s} {'GMI(1)':>9s}"
              f" {'max|dw|':>8s} {'E|dw|':>7s} {'topP':>6s} {'top sto':>8s} {'top cal':>8s}")
        for r in rows:
            if r["setting"] != name:
                continue
            extra = ""
            if r["arm"].startswith("ur"):
                extra = (f" {r['max_abs_dw']:8.4f} {r['mean_abs_dw']:7.4f} {r['top_bin_P']:6.3f}"
                         f" {r['top_bin_stored']:8.4f} {r['top_bin_cal']:8.4f}")
            if r["arm"].startswith("us"):
                extra = f"  Delta={r['Delta']:.5f}"
            print(f"{r['arm']:5s} {r['bins']:4d} {r['levels']:4d} {r['mi']:9.6f} {r['gmi_opt']:9.6f}"
                  f" {r['s_star']:6.3f} {r['gmi_s1']:9.6f}" + extra)
    print("\nMC check", json.dumps(mc, indent=1))
