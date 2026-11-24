"""Matching against exact trellis ML on the repetition memory, at equal readout.

Question: with the measurements held fixed, how large is the logical-error gap between
minimum-weight matching and exact ML, and does that gap grow with code distance?

Model: the same phenomenological memory as experiments/distance_scaling.py. final_flip is on,
so there are T = d noisy rounds and d + 1 data-flip layers, then a perfect final round.
Setting A is p = 0.06, sigma = 0.6, d = 3 to 11. Setting B is p = 0.04, sigma = 0.6, d = 3 to 9.
Each shot is decoded by both decoders at five readouts: hard, MI-optimal 1 to 3 reliability bits,
and continuous. Failure columns are the five ML decisions, then the five matching decisions.

Usage, from the repository root:
  python experiments/decoder_gap.py run [--out DIR] [--smoke] [--settings AB]
  python experiments/decoder_gap.py analyze [--out DIR]
RBD_WORKERS sets the worker count. A smoke run is one chunk per cell and prints a projected
wall time for the full shot budget.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "feasibility", "readout-bit-depth"))
import common as C

SEED = 20261119
ARM_SPEC = [("hard", 0), ("mi1", 1), ("mi2", 2), ("mi3", 3), ("cont", None)]
SETTINGS = [
    {"name": "A", "p": 0.06, "sigma": 0.6,
     "shots": {3: 200_000, 5: 200_000, 7: 200_000, 9: 200_000, 11: 100_000}},
    {"name": "B", "p": 0.04, "sigma": 0.6,
     "shots": {3: 200_000, 5: 200_000, 7: 200_000, 9: 200_000}},
]
CHUNK = {3: 10_000, 5: 10_000, 7: 10_000, 9: 10_000, 11: 2_500}
REF = os.path.join(ROOT, "results", "2026-11-12-distance-scaling", "summary.json")
DEFAULT_OUT = os.path.join(ROOT, "results", "decoder-gap")


def build_arms(sigma):
    """Five readouts: hard, MI-optimal 1 to 3 bits, and continuous."""
    arms = []
    for name, bits in ARM_SPEC:
        if name == "cont":
            arms.append({"name": name, "bits": None, "thr": None, "llr": None,
                         "mi": C.continuous_mi(sigma)})
        else:
            thr, llr, mi = C.quantizer(sigma, bits)
            arms.append({"name": name, "bits": bits, "thr": thr.tolist(), "llr": llr.tolist(), "mi": mi})
    return arms


def readout_llr(y, sigma, arm):
    if arm["name"] == "cont":
        return C.signed_llr(y, sigma, "cont")
    return C.signed_llr(y, sigma, arm["bits"], (np.asarray(arm["thr"]), np.asarray(arm["llr"])))


def decode_chunk(d, p, sigma, shots, seed, arms):
    """Decode one chunk with both decoders. Returns the (shots, 2 * arms) failure matrix.

    Columns are ML for each arm, then matching for each arm. The seed draws only the sample,
    so the same seed repeats the same failures.
    """
    HZ, lz = C.repetition_memory_code(d)
    H, F = C.spacetime(HZ, lz, d, final_flip=True)
    wdata = float(np.log((1 - p) / p))
    rng = np.random.default_rng(seed)
    _, y, final, det, truth = C.sample(rng, HZ, lz, d, p, sigma, shots, final_flip=True)
    narm = len(arms)
    fails = np.zeros((shots, 2 * narm), bool)
    mc = d - 1
    trellis_chunk = max(16, (1 << 15) >> d)
    for j, arm in enumerate(arms):
        llr = readout_llr(y, sigma, arm)
        fails[:, j] = (C.trellis_ml(d, p, llr, final, chunk=trellis_chunk, final_flip=True) > 0) != truth
        if arm["name"] == "hard":
            pred = C.matching_fixed(H, F, wdata, float(arm["llr"][0]), d, d, mc).decode_batch(det)[:, 0]
        else:
            pred = C.matching_per_shot(H, F, wdata, np.abs(llr).reshape(shots, -1), det)
        if len(pred) != shots:
            raise RuntimeError(f"matching returned {len(pred)} predictions for {shots} shots")
        fails[:, narm + j] = pred != truth
    return fails


def task(args):
    s_idx, d, c, shots, p, sigma, arms = args
    t0 = time.perf_counter()
    fails = decode_chunk(d, p, sigma, shots, [SEED, s_idx, d, c], arms)
    return s_idx, d, c, C.tally(fails), time.perf_counter() - t0


def selected(which):
    names = list(which)
    out = [s for s in SETTINGS if s["name"] in names]
    if len(out) != len(names) or any(ch not in "AB" for ch in names):
        raise SystemExit(f"settings must be a subset of AB, got {which!r}")
    return out


def run(out, smoke, which, workers):
    t0 = time.time()
    settings = []
    tasks = []
    for s in selected(which):
        s_idx = next(i for i, spec in enumerate(SETTINGS) if spec["name"] == s["name"])
        arms = build_arms(s["sigma"])
        shots = {d: (CHUNK[d] if smoke else n) for d, n in s["shots"].items()}
        settings.append({"name": s["name"], "index": s_idx, "p": s["p"], "sigma": s["sigma"], "arms": arms,
                         "shots": shots, "chunk": {d: CHUNK[d] for d in shots}})
        for d, n in shots.items():
            for c in range(n // CHUNK[d]):
                tasks.append((s_idx, d, c, CHUNK[d], s["p"], s["sigma"], arms))
    tasks.sort(key=lambda a: -(a[1] * (2 ** a[1])))
    print(f"decoder_gap: {len(tasks)} tasks on {workers} workers, smoke={smoke}", flush=True)
    res = {}
    with Pool(workers) as pool:
        for i, (s_idx, d, c, tally, secs) in enumerate(pool.imap_unordered(task, tasks)):
            res.setdefault((s_idx, d), []).append((c, tally, secs))
            if (i + 1) % max(1, len(tasks) // 20) == 0 or i + 1 == len(tasks):
                print(f"decoder_gap: {i + 1}/{len(tasks)} tasks, {time.time() - t0:.0f} s", flush=True)
    for s in settings:
        s["cells"] = []
        for d in s["shots"]:
            parts = sorted(res[(s["index"], d)], key=lambda a: a[0])
            s["cells"].append({"d": d, "tally": C.tally_to_json(C.merge([a[1] for a in parts])),
                               "cpu_seconds": float(sum(a[2] for a in parts))})
    wall = time.time() - t0
    meta = {"seed": SEED, "model": "phenomenological bit flips, T = d noisy rounds, d + 1 flip layers, "
                                   "perfect final round; exact trellis ML and matching on the same shots",
            "arm_order": "ML columns for hard, mi1, mi2, mi3, cont, then the same five for matching",
            "workers": workers, "smoke": smoke, "seconds": wall, "settings_requested": which,
            "omitted": [s["name"] for s in SETTINGS if s["name"] not in which],
            "versions": versions()}
    if smoke:
        meta["projection"] = projection(settings, workers, wall)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "raw.json"), "w") as fh:
        json.dump({"meta": meta, "settings": settings}, fh, indent=1)
    print(f"decoder_gap: wrote {os.path.join(out, 'raw.json')}, {wall:.0f} s", flush=True)
    if smoke:
        p = meta["projection"]
        print(f"decoder_gap: projected full wall {p['wall_hours']:.2f} h "
              f"({p['cpu_hours']:.2f} cpu-h on {workers} workers)", flush=True)
        for row in p["by_setting"]:
            print(f"decoder_gap: setting {row['name']} projected wall {row['wall_hours']:.2f} h", flush=True)


def projection(settings, workers, wall):
    """Scale the smoke chunk times to the full shot table. Smoke runs one chunk per cell."""
    cpu = 0.0
    rows = []
    for s in settings:
        spec = next(x for x in SETTINGS if x["name"] == s["name"])
        part = 0.0
        for cell in s["cells"]:
            d = cell["d"]
            part += cell["cpu_seconds"] * (spec["shots"][d] / s["shots"][d])
        cpu += part
        rows.append({"name": s["name"], "cpu_hours": part / 3600, "wall_hours": part / workers / 3600})
    return {"cpu_hours": cpu / 3600, "wall_hours": cpu / workers / 3600, "smoke_wall_seconds": wall,
            "by_setting": rows}


def versions():
    import scipy
    import pymatching
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "pymatching": pymatching.__version__}


def ratio(t, i, j):
    n = t["n"]
    a, b = t["k"][i] / n, t["k"][j] / n
    if b == 0:
        return float("nan"), float("nan")
    r = a / b
    cov = C.second_moment(t, i, j) - a * b
    var = (a * (1 - a) + r ** 2 * b * (1 - b) - 2 * r * cov) / (n * b ** 2)
    return float(r), float(np.sqrt(max(var, 0.0)))


def fit_slope(ds, yy, ss):
    ok = np.isfinite(yy) & np.isfinite(ss) & (ss > 0)
    if ok.sum() < 2:
        return None
    (slope, icpt), cov = np.polyfit(ds[ok], yy[ok], 1, w=1 / ss[ok], cov="unscaled")
    return {"slope_per_d": float(slope), "slope_se": float(np.sqrt(cov[0, 0])), "intercept": float(icpt)}


def cell_stats(tally, arms):
    t = C.tally_from_json(tally) if "n" in tally and not isinstance(tally["k"], np.ndarray) else tally
    narm = len(arms)
    cont = next(j for j, a in enumerate(arms) if a["name"] == "cont")
    rows = {}
    for j, a in enumerate(arms):
        p_ml, se_ml = C.rate(t, j)
        p_mw, se_mw = C.rate(t, narm + j)
        q_diff, q_se = C.diff(t, j, cont)
        a_diff, a_se = C.diff(t, narm + j, j)
        q_ratio, q_rse = ratio(t, j, cont)
        a_ratio, a_rse = ratio(t, narm + j, j)
        excess = (t["k"][narm + j] - t["k"][cont]) / t["n"]
        if abs((p_ml - C.rate(t, cont)[0]) + (p_mw - p_ml) - excess) > 1e-12:
            raise RuntimeError(f"gap split does not add up for {a['name']}")
        rows[a["name"]] = {
            "p_ml": p_ml, "se_ml": se_ml, "p_mw": p_mw, "se_mw": se_mw,
            "quant_diff": q_diff, "quant_se": q_se, "algo_diff": a_diff, "algo_se": a_se,
            "quant_ratio": q_ratio, "quant_ratio_se": q_rse, "algo_ratio": a_ratio, "algo_ratio_se": a_rse,
            "ln_algo_ratio": float(np.log(a_ratio)) if a_ratio > 0 else float("nan"),
            "ln_algo_ratio_se": a_rse / a_ratio if a_ratio > 0 else float("nan"),
            "ln_quant_ratio": float(np.log(q_ratio)) if q_ratio > 0 else float("nan"),
            "ln_quant_ratio_se": q_rse / q_ratio if q_ratio > 0 else float("nan")}
    return rows


def analyze(out):
    with open(os.path.join(out, "raw.json")) as fh:
        raw = json.load(fh)
    summary = {"meta": raw["meta"], "settings": []}
    for s in raw["settings"]:
        arms = s["arms"]
        cells = []
        for cell in s["cells"]:
            cells.append({"d": cell["d"], "shots": cell["tally"]["n"], "cpu_seconds": cell.get("cpu_seconds"),
                          "arms": cell_stats(cell["tally"], arms)})
        ds = np.array([c["d"] for c in cells], float)
        growth = {}
        for name in [a["name"] for a in arms]:
            growth[name] = {
                "algo": fit_slope(ds, np.array([c["arms"][name]["ln_algo_ratio"] for c in cells]),
                                  np.array([c["arms"][name]["ln_algo_ratio_se"] for c in cells])),
                "quant": fit_slope(ds, np.array([c["arms"][name]["ln_quant_ratio"] for c in cells]),
                                   np.array([c["arms"][name]["ln_quant_ratio_se"] for c in cells]))}
        summary["settings"].append({"name": s["name"], "p": s["p"], "sigma": s["sigma"], "cells": cells,
                                    "growth": growth})
    summary["cross_check"] = cross_check(summary)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    write_text(summary, out)
    draw(summary, out)
    print(f"decoder_gap: wrote summary.json, summary.txt, figure.png in {out}")


def cross_check(summary):
    """ML ratios against the distance-scaling run. The shots are independent."""
    if not os.path.exists(REF):
        return {"missing": True, "rows": []}
    with open(REF) as fh:
        ref = json.load(fh)
    rows = []
    for s in summary["settings"]:
        other = next((x for x in ref["settings"] if x["p"] == s["p"] and x["sigma"] == s["sigma"]), None)
        if other is None:
            continue
        by_d = {c["d"]: c for c in other["cells"]}
        for cell in s["cells"]:
            src = by_d.get(cell["d"])
            if src is None:
                continue
            for name in ("hard", "mi1", "mi2", "mi3", "cont"):
                a, b = cell["arms"][name], src["arms"][name]
                for kind, x, sx, y, sy in (
                        ("ratio", a["quant_ratio"], a["quant_ratio_se"], b["ratio"], b["ratio_se"]),
                        ("p_ml", a["p_ml"], a["se_ml"], b["p_l"], b["se"])):
                    den = float(np.sqrt(sx ** 2 + sy ** 2))
                    z = (x - y) / den if den > 0 else (0.0 if x == y else float("inf"))
                    rows.append({"setting": s["name"], "d": cell["d"], "arm": name, "kind": kind,
                                 "this": x, "this_se": sx, "ref": y, "ref_se": sy, "z": float(z)})
    return {"missing": False, "rows": rows}


def write_text(summary, out):
    L = []
    w = L.append
    m = summary["meta"]
    w("Matching against exact ML, repetition memory, same shots")
    w(f"Model: {m['model']}. Seed {m['seed']}. {m['arm_order']}.")
    w("Errors are one standard error. Differences and ratios are paired.")
    w("Quantization loss is P_ML(b) - P_ML(cont). Decoder loss is P_MWPM(b) - P_ML(b).")
    w("")
    for s in summary["settings"]:
        w(f"Setting {s['name']}: p = {s['p']}, sigma = {s['sigma']}")
        w("   d   shots  arm    P_ML                 P_MWPM               MWPM-ML              MWPM/ML          "
          "ML/ML_cont")
        for c in s["cells"]:
            for name in ("hard", "mi1", "mi2", "mi3", "cont"):
                a = c["arms"][name]
                w(f"  {c['d']:2d}  {c['shots']:7d}  {name:5s}  {a['p_ml']:.6f}+-{a['se_ml']:.6f}  "
                  f"{a['p_mw']:.6f}+-{a['se_mw']:.6f}  {a['algo_diff']:+.6f}+-{a['algo_se']:.6f}  "
                  f"{a['algo_ratio']:.4f}+-{a['algo_ratio_se']:.4f}  "
                  f"{a['quant_ratio']:.4f}+-{a['quant_ratio_se']:.4f}")
        w("")
        w("  Growth of ln(ratio) per unit of d, weighted linear fit")
        for name in ("hard", "mi1", "mi2", "mi3", "cont"):
            for kind in ("algo", "quant"):
                if name == "cont" and kind == "quant":
                    continue
                g = s["growth"][name][kind]
                label = "ln(MWPM/ML)" if kind == "algo" else "ln(ML/ML_cont)"
                if g is None:
                    w(f"  {name:5s} {label}: not fitted")
                else:
                    w(f"  {name:5s} {label}: slope {g['slope_per_d']:+.5f} +- {g['slope_se']:.5f}")
        w("")
        w("  " + claim(s))
        w("")
    cc = summary["cross_check"]
    w("ML against the 2026-11-12 distance scan, independent shots, same model")
    if cc["missing"]:
        w("  reference summary.json is missing")
    else:
        w("  setting d arm   this ratio          scan ratio          z     this P_ML           scan P_ML           z")
        for s in summary["settings"]:
            ds = sorted({r["d"] for r in cc["rows"] if r["setting"] == s["name"]})
            for d in ds:
                for arm in ("hard", "mi1", "mi2", "mi3", "cont"):
                    rq = next(r for r in cc["rows"] if r["setting"] == s["name"] and r["d"] == d
                              and r["arm"] == arm and r["kind"] == "ratio")
                    pq = next(r for r in cc["rows"] if r["setting"] == s["name"] and r["d"] == d
                              and r["arm"] == arm and r["kind"] == "p_ml")
                    w(f"  {s['name']:7s} {d:2d} {arm:5s}  {rq['this']:.4f}+-{rq['this_se']:.4f}  "
                      f"{rq['ref']:.4f}+-{rq['ref_se']:.4f}  {rq['z']:+5.1f}  "
                      f"{pq['this']:.6f}+-{pq['this_se']:.6f}  {pq['ref']:.6f}+-{pq['ref_se']:.6f}  {pq['z']:+5.1f}")
        flagged = [r for r in cc["rows"] if abs(r["z"]) > 2]
        w(f"  {len(flagged)} of {len(cc['rows'])} comparisons differ by more than 2 standard errors")
    w("")
    omitted = m.get("omitted") or []
    if omitted:
        w("Settings not run: " + ", ".join(omitted) + ".")
        if m.get("omit_reason"):
            w(m["omit_reason"])
    w(f"Runtime {m['seconds']:.0f} s on {m['workers']} workers. Versions: " +
      ", ".join(f"{k} {v}" for k, v in m["versions"].items()))
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def claim(s):
    """State what the slopes say about the decoder gap."""
    hard = s["growth"]["hard"]["algo"]
    mi1 = s["growth"]["mi1"]["algo"]
    quant = s["growth"]["hard"]["quant"]
    ratios = [c["arms"]["mi1"]["algo_ratio"] for c in s["cells"]]
    last = s["cells"][-1]
    last_r, last_se = last["arms"]["mi1"]["algo_ratio"], last["arms"]["mi1"]["algo_ratio_se"]
    lo, hi = min(ratios), max(ratios)
    parts = [f"Setting {s['name']}: mi1 Matching/ML spans {lo:.3f} to {hi:.3f}."]
    if last_r - 1.02 > 2 * last_se:
        parts.append(f"At d = {last['d']} the 1-bit ratio is {last_r:.3f} +- {last_se:.3f}, above 1.02.")
    else:
        parts.append(f"The 1-bit ratio stays consistent with about 1.02; at d = {last['d']} it is "
                     f"{last_r:.3f} +- {last_se:.3f}.")
    if hard is None or quant is None or mi1 is None:
        parts.append("A slope is missing.")
        return " ".join(parts)
    if hard["slope_per_d"] > 2 * hard["slope_se"]:
        parts.append(f"The hard-readout decoder gap rises with d, slope {hard['slope_per_d']:+.4f} +- "
                     f"{hard['slope_se']:.4f} per unit d.")
    elif hard["slope_per_d"] < -2 * hard["slope_se"]:
        parts.append(f"The hard-readout decoder gap falls with d, slope {hard['slope_per_d']:+.4f} +- "
                     f"{hard['slope_se']:.4f} per unit d.")
    else:
        parts.append(f"The hard-readout decoder gap has no resolved slope against d "
                     f"({hard['slope_per_d']:+.4f} +- {hard['slope_se']:.4f}).")
    parts.append(f"mi1 ln(MWPM/ML) slope {mi1['slope_per_d']:+.4f} +- {mi1['slope_se']:.4f}.")
    parts.append(f"Hard-readout ln(ML/ML_cont) slope {quant['slope_per_d']:+.4f} +- {quant['slope_se']:.4f}.")
    if abs(quant["slope_per_d"]) > 0 and abs(mi1["slope_per_d"]) < abs(quant["slope_per_d"]) / 3:
        parts.append("The 1-bit decoder-gap slope is smaller than one third of the hard quantization slope.")
    else:
        parts.append("The 1-bit decoder-gap slope is not smaller than one third of the hard quantization slope.")
    return " ".join(parts)


def draw(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED = "#0b0b0b", "#8a8984"
    BITS = {"mi1": "#1b4a85", "mi2": "#2a78d6", "mi3": "#86b3e8"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    n = len(summary["settings"])
    fig, axes = plt.subplots(n, 2, figsize=(12, 3.8 * n), squeeze=False, facecolor="white")
    for row, s in enumerate(summary["settings"]):
        ds = [c["d"] for c in s["cells"]]
        left, right = axes[row]
        for name, color in [("hard", INK), *BITS.items()]:
            r = np.array([c["arms"][name]["quant_ratio"] for c in s["cells"]])
            e = np.array([c["arms"][name]["quant_ratio_se"] for c in s["cells"]])
            left.errorbar(ds, r, yerr=2 * e, color=color, marker="o", ms=5, lw=1.8, capsize=2, label=name)
        left.axhline(1.0, color=MUTED, ls=":", lw=1)
        left.set_xlabel("distance d")
        left.set_ylabel("P(ML) / P(ML continuous), 2 SE")
        left.set_title(f"Quantization loss, p = {s['p']}")
        left.grid(alpha=0.25)
        left.legend(frameon=False, fontsize=8)
        for name, color, mk in [("hard", INK, "o"), ("mi1", BITS["mi1"], "o"), ("mi2", BITS["mi2"], "o"),
                                ("mi3", BITS["mi3"], "o"), ("cont", MUTED, "s")]:
            r = np.array([c["arms"][name]["algo_ratio"] for c in s["cells"]])
            e = np.array([c["arms"][name]["algo_ratio_se"] for c in s["cells"]])
            right.errorbar(ds, r, yerr=2 * e, color=color, marker=mk, ms=5, lw=1.8, capsize=2, label=name)
        right.axhline(1.0, color=MUTED, ls=":", lw=1)
        right.set_xlabel("distance d")
        right.set_ylabel("P(matching) / P(ML), 2 SE")
        right.set_title(f"Decoder loss, p = {s['p']}")
        right.grid(alpha=0.25)
        right.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figure.png"), dpi=150, facecolor="white")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--settings", default="AB")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.out, args.smoke, args.settings, C.WORKERS)
    else:
        analyze(args.out)


if __name__ == "__main__":
    main()
