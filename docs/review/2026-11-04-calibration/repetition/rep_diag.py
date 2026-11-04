"""Paired diagnostic of the uniform truncation baseline on the repetition memory with exact trellis ML.

Setting copied from the prototype repetition.py bits_task: repetition_memory_code(d), spacetime with
T = d, sample with p = 0.06, sigma = 0.6, trellis_ml decoder, failure = (log odds > 0) != truth.
All arms are decoded on the same shots. The prototype is imported read-only.

Usage:
  rep_diag.py repro   small fresh-seed run of cont and mi2 at d = 5 and d = 7, compared with results.txt
  rep_diag.py full    every arm at d = 5 and d = 7, 200000 shots each
"""
import json
import os
import sys
import time
from multiprocessing import Pool

PROTO = "/Users/shufengc/Desktop/ELEN6887/project/feasibility/readout-bit-depth"
sys.path.insert(0, PROTO)
import numpy as np                      # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
import common as C                      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 61104729                          # fresh, distinct from 20261102 and 20261103
P, SIGMA = 0.06, 0.6
CHUNK = 20_000
WORKERS = 5
ARMS = ["cont", "hard", "mi1", "mi2", "mi3", "ur2", "ur3", "ur4", "ur6",
        "uc2", "uc3", "uc4", "uc6", "us1", "us2", "us3"]

# saved prototype numbers, results.txt section 4, exact ML
SAVED = {5: {"n": 200_000, "cont": 0.02248, "mi2": 0.02285},
         7: {"n": 400_000, "cont": 0.01071, "mi2": 0.01107}}


# ------------------------------------------------------------------ arm construction
def uc_thresholds(sigma, b):
    """|y| thresholds of the bins that uniform_q induces: q boundaries (k + 1/2) 2^-b, k < 2^(b-1)."""
    qk = (np.arange(2 ** (b - 1)) + 0.5) * 2.0 ** -b
    return np.sort(0.5 * sigma ** 2 * np.log((1 - qk) / qk))


def us_thresholds(sigma, b):
    """Uniform |y| quantizer with 2^b bins, thresholds k Delta, Delta maximizing quantized_mi."""
    L = 2 ** b
    ks = np.arange(1, L)
    f = lambda D: -C.quantized_mi(sigma, D * ks)
    grid = np.linspace(0.002, 3.0 / (L - 1) + 0.5, 4000)
    vals = np.array([f(D) for D in grid])
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
    D = r.x if r.fun <= vals[i] else grid[i]
    return D * ks, float(D)


def build_tables(sigma):
    """arm -> ("cont", None) | ("table", (thr, llr)) | ("ur", b)."""
    tab, info = {}, {}
    tab["cont"] = ("cont", None)
    info["cont"] = {"bins": "inf", "mi": C.continuous_mi(sigma)}
    thr, wl, mi = C.quantizer(sigma, 0)
    tab["hard"] = ("table", (thr, wl))
    info["hard"] = {"bins": 1, "thr": thr.tolist(), "llr": wl.tolist(), "mi": mi}
    for b in (1, 2, 3):
        thr, wl, mi = C.quantizer(sigma, b)
        tab[f"mi{b}"] = ("table", (thr, wl))
        info[f"mi{b}"] = {"bins": len(wl), "thr": thr.tolist(), "llr": wl.tolist(), "mi": mi}
    for b in (2, 3, 4, 6):
        thr = uc_thresholds(sigma, b)
        wl = C.bin_llr(sigma, thr)
        tab[f"ur{b}"] = ("ur", b)
        # ur weights per bin: the bin with |y| below thr[0] holds the largest q, so the level order
        # from low |y| to high |y| is 1/2, (2^(b-1)-1) 2^-b, ..., 2^-b, then the zero bin held at 2^-(b+2)
        step = 2.0 ** -b
        levels = np.concatenate([np.arange(2 ** (b - 1), 0, -1) * step, [step / 4]])
        info[f"ur{b}"] = {"bins": len(levels), "thr": thr.tolist(),
                          "llr": np.log((1 - levels) / levels).tolist(),
                          "mi": C.quantized_mi(sigma, thr)}
        tab[f"uc{b}"] = ("table", (thr, wl))
        info[f"uc{b}"] = {"bins": len(wl), "thr": thr.tolist(), "llr": wl.tolist(),
                          "mi": C.quantized_mi(sigma, thr)}
    for b in (1, 2, 3):
        thr, D = us_thresholds(sigma, b)
        wl = C.bin_llr(sigma, thr)
        tab[f"us{b}"] = ("table", (thr, wl))
        info[f"us{b}"] = {"bins": len(wl), "delta": D, "thr": thr.tolist(), "llr": wl.tolist(),
                          "mi": C.quantized_mi(sigma, thr)}
    return tab, info


def arm_llr(y, kind, arg):
    if kind == "cont":
        return C.signed_llr(y, SIGMA, "cont")
    if kind == "ur":
        return C.uniform_llr(y, SIGMA, arg)
    return C.signed_llr(y, SIGMA, 1, arg)


# ------------------------------------------------------------------ worker
def task(args):
    d, shots, seed, arms, tab = args
    HZ, lz = C.repetition_memory_code(d)
    T = d
    rng = np.random.default_rng(seed)
    _, y, final, det, truth = C.sample(rng, HZ, lz, T, P, SIGMA, shots)
    fails = np.zeros((shots, len(arms)), bool)
    bincheck = {}
    for j, a in enumerate(arms):
        kind, arg = tab[a]
        L = arm_llr(y, kind, arg)
        fails[:, j] = (C.trellis_ml(d, P, L, final) > 0) != truth
        if a.startswith("ur"):
            # the ur and uc arms must induce the same partition of (sign, |y|)
            b = int(a[2:])
            thr, wl = tab[f"uc{b}"][1]
            idx_uc = np.searchsorted(thr, np.abs(y))
            q = np.exp(-np.logaddexp(0, np.abs(2 * y / SIGMA ** 2)))
            qb = C.uniform_q(q, b)
            # map each ur level back to its bin index, lowest |y| bin first
            step = 2.0 ** -b
            levels = np.concatenate([np.arange(2 ** (b - 1), 0, -1) * step, [step / 4]])
            idx_ur = np.argmin(np.abs(qb[..., None] - levels), axis=-1)
            bincheck[a] = int(np.sum(idx_ur != idx_uc))
    return d, C.tally(fails), bincheck


# ------------------------------------------------------------------ statistics
def ratio(t, i, j):
    """P_i / P_j on paired shots, delta-method standard error."""
    n = t["n"]
    Pi, Pj = t["k"][i] / n, t["k"][j] / n
    Pij = C.second_moment(t, i, j)
    vi, vj, cij = Pi * (1 - Pi) / n, Pj * (1 - Pj) / n, (Pij - Pi * Pj) / n
    R = Pi / Pj
    var = vi / Pj ** 2 + Pi ** 2 * vj / Pj ** 4 - 2 * Pi * cij / Pj ** 3
    return float(R), float(np.sqrt(max(var, 0.0)))


def run(mode):
    t0 = time.time()
    tab, info = build_tables(SIGMA)
    if mode == "repro":
        arms = ["cont", "mi2"]
        shots = {5: 100_000, 7: 100_000}
        stream = 99
    elif mode == "full":
        arms = ARMS
        shots = {5: 200_000, 7: 200_000}
        stream = 1
    else:  # "big": supplementary run on an independent stream, every arm, 2e6 shots per d
        arms = ARMS
        shots = {5: 2_000_000, 7: 2_000_000}
        stream = 2
    tasks = [(d, CHUNK, [SEED, stream, d, c], arms, tab) for d in (7, 5) for c in range(shots[d] // CHUNK)]
    with Pool(WORKERS) as pool:
        res = pool.map(task, tasks, chunksize=1)
    out = {"mode": mode, "seed": SEED, "stream": stream, "p": P, "sigma": SIGMA, "arms": arms,
           "info": {a: info[a] for a in arms}, "settings": {}}
    for d in (5, 7):
        ts = [t for dd, t, _ in res if dd == d]
        bc = {}
        for dd, _, b in res:
            if dd == d:
                for k, v in b.items():
                    bc[k] = bc.get(k, 0) + v
        t = C.merge(ts)
        ic = arms.index("cont")
        rows = []
        for i, a in enumerate(arms):
            pl, se = C.rate(t, i)
            r, rse = ratio(t, i, ic)
            dl, dse = C.diff(t, i, ic)
            rows.append({"arm": a, "bins": info[a]["bins"], "mi": info[a]["mi"], "k": int(t["k"][i]),
                         "p_l": pl, "se": se, "ratio": r, "ratio_se": rse, "diff": dl, "diff_se": dse})
        extra = {}
        if mode in ("full", "big"):
            for b in (2, 3, 4, 6):
                extra[f"ur{b}-uc{b}"] = C.diff(t, arms.index(f"ur{b}"), arms.index(f"uc{b}"))
                extra[f"uc{b}-mi2"] = C.diff(t, arms.index(f"uc{b}"), arms.index("mi2"))
            for b in (1, 2, 3):
                extra[f"us{b}-mi{b}"] = C.diff(t, arms.index(f"us{b}"), arms.index(f"mi{b}"))
            extra["ur6-mi2"] = C.diff(t, arms.index("ur6"), arms.index("mi2"))
            extra["ur4-mi2"] = C.diff(t, arms.index("ur4"), arms.index("mi2"))
            extra["uc3-mi3"] = C.diff(t, arms.index("uc3"), arms.index("mi3"))
            extra["uc4-mi3"] = C.diff(t, arms.index("uc4"), arms.index("mi3"))
            extra["uc2-mi1"] = C.diff(t, arms.index("uc2"), arms.index("mi1"))
            extra["ur6-uc4"] = C.diff(t, arms.index("ur6"), arms.index("uc4"))
            extra["us2-uc4"] = C.diff(t, arms.index("us2"), arms.index("uc4"))
        else:
            sv = SAVED[d]
            for a in ("cont", "mi2"):
                i = arms.index(a)
                pl, se = C.rate(t, i)
                sse = np.sqrt(sv[a] * (1 - sv[a]) / sv["n"])
                extra[f"{a}_vs_saved"] = {"new": pl, "new_se": se, "saved": sv[a], "saved_se": float(sse),
                                          "z": float((pl - sv[a]) / np.sqrt(se ** 2 + sse ** 2))}
            extra["mi2-cont_new"] = C.diff(t, arms.index("mi2"), ic)
        out["settings"][str(d)] = {"d": d, "T": d, "n": t["n"], "rows": rows, "extra": extra,
                                   "bin_mismatch_ur_uc": bc, "tally": C.tally_to_json(t)}
    out["seconds"] = time.time() - t0
    path = os.path.join(HERE, f"{mode}.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    report(out)


def report(out):
    lines = [f"mode {out['mode']}, seed {out['seed']} stream {out['stream']}, p={out['p']}, sigma={out['sigma']}, "
             f"{out['seconds']:.1f} s"]
    if out["mode"] in ("full", "big"):
        lines.append("arm tables")
        for a in out["arms"]:
            inf = out["info"][a]
            lines.append(f"  {a:5s} bins {inf['bins']!s:>3s} MI {inf['mi']:.4f} "
                         f"thr {np.round(inf.get('thr', []), 4).tolist()} llr {np.round(inf.get('llr', []), 3).tolist()}"
                         + (f" delta {inf['delta']:.4f}" if "delta" in inf else ""))
    for d in ("5", "7"):
        s = out["settings"][d]
        lines.append(f"d={s['d']} T={s['T']} n={s['n']}")
        lines.append("  arm   bins  MI      P_L                 P/P_cont          P - P_cont")
        for r in s["rows"]:
            lines.append(f"  {r['arm']:5s} {r['bins']!s:>4s}  {r['mi']:.4f}  {r['p_l']:.5f}+-{r['se']:.5f}  "
                         f"{r['ratio']:.3f}+-{r['ratio_se']:.3f}  {r['diff']:+.5f}+-{r['diff_se']:.5f}")
        for k, v in s["extra"].items():
            if isinstance(v, dict):
                lines.append(f"  {k}: new {v['new']:.5f}+-{v['new_se']:.5f} saved {v['saved']:.5f}+-{v['saved_se']:.5f} "
                             f"z {v['z']:+.2f}")
            else:
                lines.append(f"  {k}: {v[0]:+.5f}+-{v[1]:.5f} ({v[0] / v[1] if v[1] > 0 else float('nan'):+.1f} SE)")
        if s["bin_mismatch_ur_uc"]:
            lines.append(f"  ur/uc bin mismatches over all readouts: {s['bin_mismatch_ur_uc']}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(HERE, f"{out['mode']}.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
