"""Readout quantizers against code distance on the repetition memory, decoded by exact trellis ML.

Question: does the logical penalty of a quantized readout grow with distance, and does the threshold
that minimizes logical error follow the mutual information (MI) of the readout channel or its
Bhattacharyya parameter Z? MI sets the capacity. Z sets the exponent of every pairwise error, so it
should take over far below threshold, where long failure paths dominate.

Model: phenomenological bit flips with the final flip layer, T = d noisy rounds and d + 1 flip
layers. Readout y = (1 - 2 s) + sigma N(0, 1). Setting A is p = 0.06, sigma = 0.6, d = 3 to 11, the
repetition setting of the baseline. Setting B is p = 0.04, sigma = 0.6, d = 3 to 9, further below
threshold with the same readout channel, so the MI-optimal and Z-optimal thresholds are unchanged.
Every shot is decoded once per arm: hard, continuous, MI-optimal and Z-optimal quantizers with 1 to 3
reliability bits, and a scan of the 1-bit threshold t on |y|. All comparisons are paired.

Usage, from the repository root:
  python experiments/distance_scaling.py run [--out DIR] [--smoke]
  python experiments/distance_scaling.py analyze [--out DIR]
RBD_WORKERS sets the worker count.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "feasibility", "readout-bit-depth"))
import common as C

SEED = 20261112
SETTINGS = [
    {"name": "A", "p": 0.06, "sigma": 0.6,
     "shots": {3: 2_000_000, 5: 2_000_000, 7: 2_000_000, 9: 2_000_000, 11: 600_000}},
    {"name": "B", "p": 0.04, "sigma": 0.6,
     "shots": {3: 2_000_000, 5: 2_000_000, 7: 2_000_000, 9: 2_000_000}},
]
CHUNK = {3: 10_000, 5: 10_000, 7: 10_000, 9: 10_000, 11: 2_500}
SCAN_T = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
FIT_WINDOW = (0.35, 0.80)
TOLERANCES = (1.05, 1.02)
DEFAULT_OUT = os.path.join(ROOT, "results", "2026-11-12-distance-scaling")


# ------------------------------------------------------------------ arms
def build_arms(sigma):
    """Every readout arm for one sigma: name, family, bits, thresholds, LLR table, MI and Z."""
    arms = []

    def add(name, family, bits, thr):
        thr = np.asarray(thr, float)
        if family == "cont":
            arms.append({"name": name, "family": family, "bits": None, "thr": None, "llr": None,
                         "mi": C.continuous_mi(sigma), "z": C.continuous_bhattacharyya(sigma)})
        else:
            arms.append({"name": name, "family": family, "bits": bits, "thr": thr.tolist(),
                         "llr": C.bin_llr(sigma, thr).tolist(), "mi": C.quantized_mi(sigma, thr),
                         "z": C.bhattacharyya(sigma, thr)})

    add("hard", "hard", 0, [])
    add("cont", "cont", None, None)
    for b in (1, 2, 3):
        add(f"mi{b}", "mi", b, C.quantizer(sigma, b)[0])
    for b in (1, 2, 3):
        add(f"z{b}", "z", b, C.quantizer_z(sigma, b)[0])
    for t in SCAN_T:
        add(f"t{t:.2f}", "scan", 1, [t])
    return arms


def readout_llr(y, sigma, arm):
    if arm["family"] == "cont":
        return C.signed_llr(y, sigma, "cont")
    return C.signed_llr(y, sigma, arm["bits"], (np.asarray(arm["thr"]), np.asarray(arm["llr"])))


# ------------------------------------------------------------------ sampling
def task(args):
    s_idx, d, c, shots, p, sigma, arms = args
    HZ, lz = C.repetition_memory_code(d)
    rng = np.random.default_rng([SEED, s_idx, d, c])
    _, y, final, _, truth = C.sample(rng, HZ, lz, d, p, sigma, shots, final_flip=True)
    chunk = max(16, (1 << 15) >> d)          # 256 kB of trellis state per batch stays in cache
    fails = np.zeros((shots, len(arms)), bool)
    ties = np.zeros(len(arms), np.int64)
    for j, arm in enumerate(arms):
        o = C.trellis_ml(d, p, readout_llr(y, sigma, arm), final, chunk=chunk, final_flip=True)
        fails[:, j] = (o > 0) != truth
        ties[j] = int(np.sum(o == 0))
    return s_idx, d, c, C.tally(fails), ties


def run(out, smoke, workers):
    t0 = time.time()
    settings = []
    tasks = []
    for s_idx, s in enumerate(SETTINGS):
        arms = build_arms(s["sigma"])
        shots = {d: (2 * 2000 if smoke else n) for d, n in s["shots"].items()}
        chunks = {d: (2000 if smoke else CHUNK[d]) for d in shots}
        settings.append({"name": s["name"], "p": s["p"], "sigma": s["sigma"], "arms": arms,
                         "shots": shots, "chunk": chunks})
        for d, n in shots.items():
            for c in range(n // chunks[d]):
                tasks.append((s_idx, d, c, chunks[d], s["p"], s["sigma"], arms))
    tasks.sort(key=lambda a: -(a[3] * (2 ** a[1]) * a[1] * a[1]))
    print(f"distance_scaling: {len(tasks)} tasks on {workers} workers", flush=True)
    res = {}
    with Pool(workers) as pool:
        for i, (s_idx, d, c, t, ties) in enumerate(pool.imap_unordered(task, tasks)):
            res.setdefault((s_idx, d), []).append((c, t, ties))
            if (i + 1) % max(1, len(tasks) // 20) == 0:
                print(f"distance_scaling: {i + 1}/{len(tasks)} tasks, {time.time() - t0:.0f} s", flush=True)
    for s_idx, s in enumerate(settings):
        s["cells"] = []
        for d in s["shots"]:
            parts = sorted(res[(s_idx, d)], key=lambda a: a[0])
            t = C.merge([a[1] for a in parts])
            s["cells"].append({"d": d, "tally": C.tally_to_json(t),
                               "ties": sum(a[2] for a in parts).tolist(),
                               "chunk_k": [a[1]["k"].tolist() for a in parts],
                               "chunk_n": [a[1]["n"] for a in parts]})
    os.makedirs(out, exist_ok=True)
    meta = {"seed": SEED, "model": "phenomenological bit flips, T = d noisy rounds, d + 1 flip layers, "
                                   "perfect final round; exact trellis ML",
            "scan_t": SCAN_T, "workers": workers, "smoke": smoke, "seconds": time.time() - t0,
            "versions": versions()}
    with open(os.path.join(out, "raw.json"), "w") as fh:
        json.dump({"meta": meta, "settings": settings}, fh, indent=1)
    print(f"distance_scaling: wrote {os.path.join(out, 'raw.json')}, {time.time() - t0:.0f} s")


def versions():
    import scipy
    import pymatching
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "pymatching": pymatching.__version__}


# ------------------------------------------------------------------ analysis
def ratio(t, i, j):
    """Paired ratio P_i / P_j with a delta-method standard error that keeps the covariance."""
    n = t["n"]
    a, b = t["k"][i] / n, t["k"][j] / n
    if b == 0:
        return np.nan, np.nan
    r = a / b
    cov = C.second_moment(t, i, j) - a * b
    var = (a * (1 - a) + r ** 2 * b * (1 - b) - 2 * r * cov) / (n * b ** 2)
    return float(r), float(np.sqrt(max(var, 0.0)))


def fit_tstar(tv, k, n):
    """Minimum of a quadratic fit of ln P_L against the 1-bit threshold, weights 1/SE of ln P_L."""
    if np.any(k <= 0):
        return np.nan
    y = np.log(k / n)
    a, b, _ = np.polyfit(tv, y, 2, w=np.sqrt(k))
    return float(-b / (2 * a)) if a > 0 else np.nan


def through_origin(x, y, se):
    w = 1 / se ** 2
    kappa = np.sum(w * x * y) / np.sum(w * x * x)
    chi2 = np.sum(w * (y - kappa * x) ** 2)
    return float(kappa), float(chi2 / max(len(x) - 1, 1))


def analyze(out):
    with open(os.path.join(out, "raw.json")) as fh:
        raw = json.load(fh)
    rng = np.random.default_rng([SEED, 99])
    summary = {"meta": raw["meta"], "settings": []}
    for s in raw["settings"]:
        arms = s["arms"]
        names = [a["name"] for a in arms]
        ic = names.index("cont")
        one_bit = [j for j, a in enumerate(arms) if a["bits"] == 1 and FIT_WINDOW[0] <= a["thr"][0] <= FIT_WINDOW[1]]
        tv = np.array([arms[j]["thr"][0] for j in one_bit])
        cells = []
        for cell in s["cells"]:
            t = C.tally_from_json(cell["tally"])
            n = t["n"]
            rows = {}
            for j, a in enumerate(arms):
                p_l, se = C.rate(t, j)
                r, rse = ratio(t, j, ic)
                rows[a["name"]] = {"p_l": p_l, "se": se, "ratio": r, "ratio_se": rse,
                                   "ln_ratio": float(np.log(r)) if r > 0 else np.nan,
                                   "ln_ratio_se": rse / r if r > 0 else np.nan,
                                   "d_mi": arms[ic]["mi"] - a["mi"], "d_lnz": float(np.log(a["z"] / arms[ic]["z"])),
                                   "ties": cell["ties"][j]}
            pairs = {}
            for b in (1, 2, 3):
                iz, im = names.index(f"z{b}"), names.index(f"mi{b}")
                dd, dse = C.diff(t, iz, im)
                r, rse = ratio(t, iz, im)
                pairs[str(b)] = {"diff": dd, "se": dse, "z_score": dd / dse if dse > 0 else np.nan,
                                 "ratio": r, "ratio_se": rse}
            ck = np.array(cell["chunk_k"], float)
            cn = np.array(cell["chunk_n"], float)
            est = fit_tstar(tv, t["k"][one_bit].astype(float), n)
            boots = []
            for _ in range(1000):
                idx = rng.integers(0, len(cn), len(cn))
                boots.append(fit_tstar(tv, ck[idx][:, one_bit].sum(0), cn[idx].sum()))
            boots = np.array(boots)
            jbest = one_bit[int(np.argmin(t["k"][one_bit]))]
            quant = [j for j in range(len(arms)) if j != ic and t["k"][j] > 0]
            y = np.array([rows[names[j]]["ln_ratio"] for j in quant])
            yse = np.array([rows[names[j]]["ln_ratio_se"] for j in quant])
            ok = np.isfinite(y) & np.isfinite(yse) & (yse > 0)
            fits = {}
            for key in ("d_mi", "d_lnz"):
                x = np.array([rows[names[j]][key] for j in quant])
                fits[key] = dict(zip(("kappa", "chi2_dof"), through_origin(x[ok], y[ok], yse[ok])))
            need = {}
            for fam in ("mi", "z"):
                for tol in TOLERANCES:
                    cls = []
                    for b in (1, 2, 3):
                        rr = rows[f"{fam}{b}"]
                        lo, hi = rr["ratio"] - 1.96 * rr["ratio_se"], rr["ratio"] + 1.96 * rr["ratio_se"]
                        cls.append("within" if hi <= tol else ("beyond" if lo > tol else "unresolved"))
                    needed = next((b for b in (1, 2, 3) if all(c == "within" for c in cls[b - 1:])), None)
                    point = next((b for b in (1, 2, 3) if rows[f"{fam}{b}"]["ratio"] <= tol), None)
                    need[f"{fam}@{tol}"] = {"classes": cls, "bits_needed": needed, "point_estimate": point}
            cells.append({"d": cell["d"], "shots": n, "arms": rows, "z_vs_mi": pairs,
                          "tstar": {"est": est, "se": float(np.nanstd(boots)),
                                    "lo": float(np.nanpercentile(boots, 2.5)),
                                    "hi": float(np.nanpercentile(boots, 97.5)),
                                    "nan_frac": float(np.mean(np.isnan(boots))),
                                    "best_grid": arms[jbest]["thr"][0]},
                          "predictor_fit": fits, "bits_needed": need})
        growth = {}
        for name in ("hard", "mi1", "z1", "mi2", "z2", "mi3", "z3"):
            ds = np.array([c["d"] for c in cells], float)
            yy = np.array([c["arms"][name]["ln_ratio"] for c in cells])
            ss = np.array([c["arms"][name]["ln_ratio_se"] for c in cells])
            ok = np.isfinite(yy) & (ss > 0)
            if ok.sum() >= 2:
                (slope, icpt), cov = np.polyfit(ds[ok], yy[ok], 1, w=1 / ss[ok], cov="unscaled")
                growth[name] = {"slope_per_d": float(slope), "slope_se": float(np.sqrt(cov[0, 0])),
                                "intercept": float(icpt)}
        summary["settings"].append({"name": s["name"], "p": s["p"], "sigma": s["sigma"],
                                    "t_mi": arms[names.index("mi1")]["thr"][0],
                                    "t_z": arms[names.index("z1")]["thr"][0],
                                    "arms": [{k: a[k] for k in ("name", "family", "bits", "thr", "mi", "z")} for a in arms],
                                    "cells": cells, "growth": growth})
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    write_text(summary, out)
    draw(summary, out)
    print(f"distance_scaling: wrote summary.json, summary.txt, figure.png in {out}")


def write_text(summary, out):
    L = []
    w = L.append
    m = summary["meta"]
    w("Readout quantizers against code distance, repetition memory, exact trellis ML")
    w(f"Model: {m['model']}. Seed {m['seed']}. Errors are one standard error; ratios and differences are paired.")
    w("")
    for s in summary["settings"]:
        w(f"Setting {s['name']}: p = {s['p']}, sigma = {s['sigma']}, hard readout flip probability "
          f"Q(1/sigma) = {norm.sf(1 / s['sigma']):.4f}")
        w(f"  MI-optimal 1-bit threshold t_MI = {s['t_mi']:.4f}, Z-optimal t_Z = {s['t_z']:.4f}")
        w("  arm     thresholds                         MI       Z        ln(Z/Z_cont)")
        for a in s["arms"]:
            if a["family"] == "scan":
                continue
            thr = "" if a["thr"] is None else " ".join(f"{v:.3f}" for v in a["thr"])
            cz = next(x for x in s["arms"] if x["name"] == "cont")["z"]
            w(f"  {a['name']:6s}  {thr:33s}  {a['mi']:.5f}  {a['z']:.5f}  {np.log(a['z'] / cz):.5f}")
        w("")
        w("  P_L and ratio to continuous readout")
        w("   d   shots     cont               hard           mi1            z1             mi2            z2             mi3            z3")
        for c in s["cells"]:
            a = c["arms"]
            w(f"  {c['d']:2d}  {c['shots']:8d}  {a['cont']['p_l']:.6f}+-{a['cont']['se']:.6f}  " + "  ".join(
                f"{a[k]['ratio']:.4f}+-{a[k]['ratio_se']:.4f}" for k in ("hard", "mi1", "z1", "mi2", "z2", "mi3", "z3")))
        w("  Exact ties of the ML posterior, decided as bit 0 = 0: largest share of shots over all arms")
        w("  " + "   ".join(f"d={c['d']}: {max(a['ties'] for a in c['arms'].values()) / c['shots']:.2e}"
                           for c in s["cells"]))
        w("")
        w("  Z-optimal against MI-optimal at equal bits, same shots: P(z_b) - P(mi_b), z-score, ratio")
        for c in s["cells"]:
            w(f"  d={c['d']:2d}  " + "   ".join(
                f"b={b}: {c['z_vs_mi'][b]['diff']:+.6f}+-{c['z_vs_mi'][b]['se']:.6f} ({c['z_vs_mi'][b]['z_score']:+.1f} SE), "
                f"{c['z_vs_mi'][b]['ratio']:.4f}" for b in ("1", "2", "3")))
        w("")
        w("  1-bit threshold scan, P_L(t) / P_L(t_MI); logical-optimal t* from a quadratic fit of ln P_L on "
          f"t in [{FIT_WINDOW[0]}, {FIT_WINDOW[1]}], 95 percent chunk bootstrap")
        scan = [a["name"] for a in s["arms"] if a["family"] == "scan"]
        w("   d   " + " ".join(f"{n[1:]:>6s}" for n in scan) + "     t*      95% interval")
        for c in s["cells"]:
            ref = c["arms"]["mi1"]["p_l"]
            ts = c["tstar"]
            w(f"  {c['d']:2d}   " + " ".join(f"{c['arms'][n]['p_l'] / ref:6.3f}" for n in scan) +
              f"   {ts['est']:.3f}   [{ts['lo']:.3f}, {ts['hi']:.3f}]")
        w("")
        w("  Which channel figure predicts ln(P_b/P_cont) over all quantized arms: slope through the origin and chi2/dof")
        for c in s["cells"]:
            f = c["predictor_fit"]
            w(f"  d={c['d']:2d}  MI gap: kappa {f['d_mi']['kappa']:7.3f}, chi2/dof {f['d_mi']['chi2_dof']:8.2f}   "
              f"ln Z gap: kappa {f['d_lnz']['kappa']:7.3f}, chi2/dof {f['d_lnz']['chi2_dof']:8.2f}")
        w("")
        w("  Growth of ln(P_b/P_cont) with d, weighted linear fit")
        for k, g in s["growth"].items():
            w(f"  {k:5s} slope {g['slope_per_d']:+.5f} +- {g['slope_se']:.5f} per unit d")
        w("")
        w("  Reliability bits needed for P_b/P_cont within the tolerance, 95 percent interval per b")
        for c in s["cells"]:
            w(f"  d={c['d']:2d}  " + "   ".join(
                f"{k}: {v['bits_needed'] if v['bits_needed'] else 'not reached'} (point {v['point_estimate'] or '>3'})"
                for k, v in c["bits_needed"].items()))
        w("")
    w(f"Runtime {m['seconds']:.0f} s on {m['workers']} workers. Versions: " +
      ", ".join(f"{k} {v}" for k, v in m["versions"].items()))
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def draw(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#8a8984"
    BITS = {1: "#1b4a85", 2: "#2a78d6", 3: "#86b3e8"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 3, figsize=(17, 10), facecolor="white")
    for col, s in enumerate(summary["settings"][:2]):
        a = ax[0, col]
        ds = [c["d"] for c in s["cells"]]
        for name, color, ls, mk in [("hard", INK, "-", "o")] + \
                [(f"mi{b}", BITS[b], "-", "o") for b in (1, 2, 3)] + [(f"z{b}", BITS[b], "--", "s") for b in (1, 2, 3)]:
            r = np.array([c["arms"][name]["ratio"] for c in s["cells"]])
            e = np.array([c["arms"][name]["ratio_se"] for c in s["cells"]])
            a.errorbar(ds, r - 1, yerr=2 * e, color=color, ls=ls, marker=mk, ms=5, lw=1.8, capsize=2,
                       mfc=color if ls == "-" else "white", label=name)
        a.set_yscale("log")
        a.set_xlabel("distance d")
        a.set_ylabel("$P_L(b)/P_L$(cont) - 1, 2 SE bars")
        a.set_title(f"({'ab'[col]}) Penalty against distance, p = {s['p']}, sigma = {s['sigma']}", fontsize=11)
        a.grid(alpha=0.25, which="both")
        a.legend(frameon=False, fontsize=8, ncol=2)
        b = ax[1, col]
        scan = [x for x in s["arms"] if x["family"] == "scan" or x["name"] in ("mi1", "z1")]
        scan.sort(key=lambda x: x["thr"][0])
        tv = [x["thr"][0] for x in scan]
        ramp = plt.cm.Blues(np.linspace(0.35, 0.95, len(s["cells"])))
        for c, colr in zip(s["cells"], ramp):
            ref = c["arms"]["mi1"]["p_l"]
            b.plot(tv, [c["arms"][x["name"]]["p_l"] / ref for x in scan], color=colr, marker="o", ms=3.5, lw=1.6,
                   label=f"d = {c['d']}")
        b.axvline(s["t_mi"], color=ORANGE, ls="--", lw=1)
        b.axvline(s["t_z"], color=INK, ls=":", lw=1)
        b.text(s["t_mi"], 0.98, " t_MI", color=ORANGE, transform=b.get_xaxis_transform(), va="top", fontsize=9)
        b.text(s["t_z"], 0.98, " t_Z", color=INK, transform=b.get_xaxis_transform(), va="top", fontsize=9)
        b.set_ylim(0.97, 1.12)
        b.set_xlabel("1-bit threshold t on |y|")
        b.set_ylabel("$P_L(t)/P_L(t_{MI})$")
        b.set_title(f"({'de'[col]}) 1-bit threshold scan, p = {s['p']}", fontsize=11)
        b.grid(alpha=0.25)
        b.legend(frameon=False, fontsize=8)
    c = ax[0, 2]
    for s, color, mk in zip(summary["settings"], (BLUE, ORANGE), ("o", "s")):
        ds = np.array([x["d"] for x in s["cells"]], float)
        est = np.array([x["tstar"]["est"] for x in s["cells"]])
        lo = np.array([x["tstar"]["lo"] for x in s["cells"]])
        hi = np.array([x["tstar"]["hi"] for x in s["cells"]])
        off = -0.08 if s["name"] == "A" else 0.08
        c.errorbar(ds + off, est, yerr=[est - lo, hi - est], color=color, marker=mk, ms=6, lw=1.8, capsize=3,
                   label=f"t*, p = {s['p']}")
    s0 = summary["settings"][0]
    c.axhline(s0["t_mi"], color=ORANGE, ls="--", lw=1)
    c.axhline(s0["t_z"], color=INK, ls=":", lw=1)
    c.text(2.6, s0["t_mi"], "t_MI", color=ORANGE, va="bottom", fontsize=9)
    c.text(2.6, s0["t_z"], "t_Z", color=INK, va="bottom", fontsize=9)
    c.set_xlabel("distance d")
    c.set_ylabel("logical-optimal 1-bit threshold t*, 95% interval")
    c.set_title("(c) Logical-optimal threshold against distance", fontsize=11)
    c.grid(alpha=0.25)
    c.legend(frameon=False, fontsize=8.5)
    e = ax[1, 2]
    for s, ls in zip(summary["settings"], ("-", "--")):
        ds = np.array([x["d"] for x in s["cells"]], float)
        for bb in ("1", "2", "3"):
            r = np.array([x["z_vs_mi"][bb]["ratio"] for x in s["cells"]])
            se = np.array([x["z_vs_mi"][bb]["ratio_se"] for x in s["cells"]])
            e.errorbar(ds + (0.06 * int(bb) - 0.12), r, yerr=2 * se, color=BITS[int(bb)], ls=ls, marker="o", ms=5,
                       lw=1.8, capsize=2, mfc=BITS[int(bb)] if ls == "-" else "white",
                       label=f"b = {bb}, p = {s['p']}")
    e.axhline(1.0, color=MUTED, ls=":", lw=1)
    e.set_xlabel("distance d")
    e.set_ylabel("$P_L$(Z-optimal) / $P_L$(MI-optimal), 2 SE bars")
    e.set_title("(f) Z-optimal against MI-optimal at equal bits", fontsize=11)
    e.grid(alpha=0.25)
    e.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figure.png"), dpi=150, facecolor="white")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.out, args.smoke, C.WORKERS)
    else:
        analyze(args.out)


if __name__ == "__main__":
    main()
