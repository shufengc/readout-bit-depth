"""Readout quantizers against code distance on the surface code, decoded by matching.

Question: does the logical penalty of a quantized readout grow with distance on the surface code
with matching, as it does on the repetition memory with exact maximum likelihood in
experiments/distance_scaling.py?

Model: planar surface code, phenomenological bit flips with the final flip layer, T = d noisy rounds
and d + 1 flip layers, then a perfect final round. Readout y = (1 - 2 s) + sigma N(0, 1) with
sigma = sigma_for_flip(p), so the hard readout flip probability equals p. Setting A is p = 0.025 and
setting B is p = 0.030, with d = 5, 7, 9, 11 in both. Every shot is decoded once per arm: hard,
continuous, and MI-optimal quantizers with 1 to 4 reliability bits and calibrated bin weights. The
hard arm uses one fixed matching graph. Every other arm rebuilds the graph for each shot with the
measurement edge weights of that shot. All comparisons are paired.

Seeds: chunk c of a cell draws from np.random.default_rng([SEED, 1, d, setting, c]), with setting 0
for A and 1 for B. The timing, check and test streams replace the 1 by 7, 8 and 9, so they share no
shot with the evaluation. Shots per cell are fixed in SETTINGS before the run.

Usage, from the repository root:
  python experiments/surface_distance_scaling.py timing [--out DIR]
  python experiments/surface_distance_scaling.py check [--out DIR]
  python experiments/surface_distance_scaling.py replay [--out DIR]
  python experiments/surface_distance_scaling.py run [--out DIR] [--smoke]
  python experiments/surface_distance_scaling.py analyze [--out DIR]
RBD_WORKERS sets the worker count.
"""
import argparse
import json
import os
import sys
import time
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "feasibility", "readout-bit-depth"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import distance_scaling as DS
from paired_stats import ratio_stats, classify

SEED = 20261121
STREAM_EVAL, STREAM_TIMING, STREAM_CHECK, STREAM_TEST = 1, 7, 8, 9
BITS = (1, 2, 3, 4)
DISTANCES = (5, 7, 9, 11)
SETTINGS = [
    {"name": "A", "p": 0.025, "shots": {5: 200_000, 7: 400_000, 9: 400_000, 11: 480_000}},
    {"name": "B", "p": 0.030, "shots": {5: 200_000, 7: 200_000, 9: 200_000, 11: 200_000}},
]
CHUNK = 4_000
TOLERANCES = (1.05, 1.02)
CHECK = {"d": 7, "setting": 1, "shots": 40_000, "arms": ("hard", "mi2", "cont"), "limit": 2.5}
DEFAULT_OUT = os.path.join(ROOT, "results", "2026-11-19-surface-distance-scaling")
SAVED_FINAL_FLIP = os.path.join(ROOT, "results", "2026-11-12-final-flip", "out", "surface.json")
SAVED_REPETITION = os.path.join(ROOT, "results", "2026-11-12-distance-scaling", "summary.json")
SAVED_SEED, SAVED_CHUNK, REPLAY_MAX_SHOTS = 20261102, 4_000, 40_000
SAVED_MODES = {"hard": "hard", "1 bit": "mi1", "2 bits": "mi2", "3 bits": "mi3", "cont": "cont"}
MODEL = ("planar surface code, phenomenological bit flips, T = d noisy rounds, d + 1 flip layers, "
         "perfect final round; matching, one fixed graph for hard readout and one graph per shot otherwise")


# ------------------------------------------------------------------ arms
def build_arms(sigma, bits=BITS):
    """Readout arms for one sigma: hard, MI-optimal with the given reliability bits, continuous."""
    arms = []
    for b in (0,) + tuple(bits):
        thr, llr, mi = C.quantizer(sigma, b)
        assert np.all(np.diff(thr) > 0) and np.all(np.isfinite(llr)) and np.all(np.diff(llr) > 0), (b, thr, llr)
        arms.append({"name": "hard" if b == 0 else f"mi{b}", "family": "hard" if b == 0 else "mi", "bits": b,
                     "thr": thr.tolist(), "llr": llr.tolist(), "mi": mi})
    arms.append({"name": "cont", "family": "cont", "bits": None, "thr": None, "llr": None,
                 "mi": C.continuous_mi(sigma)})
    mi = [a["mi"] for a in arms]
    assert all(x < y for x, y in zip(mi, mi[1:])), mi
    return arms


def abs_llr(y, sigma, arm):
    if arm["family"] == "cont":
        return np.abs(C.signed_llr(y, sigma, "cont"))
    return np.abs(C.signed_llr(y, sigma, arm["bits"], (np.asarray(arm["thr"]), np.asarray(arm["llr"]))))


# ------------------------------------------------------------------ sampling
@lru_cache(maxsize=None)
def code(d):
    _, HZ, lz, _ = C.planar_code(d)
    H, F = C.spacetime(HZ, lz, d, final_flip=True)
    return HZ, lz, H, F


def decode_chunk(seed, d, shots, p, arms):
    """Sample one chunk from the seed and decode it with every arm. Returns the paired tally."""
    HZ, lz, H, F = code(d)
    mc, n = HZ.shape
    sigma = C.sigma_for_flip(p)
    wdata = np.log((1 - p) / p)
    rng = np.random.default_rng(seed)
    _, y, _, det, truth = C.sample(rng, HZ, lz, d, p, sigma, shots, final_flip=True)
    fails = np.zeros((shots, len(arms)), bool)
    for j, arm in enumerate(arms):
        if arm["family"] == "hard":
            pred = C.matching_fixed(H, F, wdata, arm["llr"][0], d, n, mc).decode_batch(det)[:, 0]
        else:
            pred = C.matching_per_shot(H, F, wdata, abs_llr(y, sigma, arm).reshape(shots, -1), det)
        fails[:, j] = pred != truth
    return C.tally(fails)


def task(args):
    """One chunk of a cell on the given seed stream, with the seconds used."""
    s_idx, d, c, shots, p, arms, stream = args
    t0 = time.time()
    t = decode_chunk([SEED, stream, d, s_idx, c], d, shots, p, arms)
    return s_idx, d, c, t, time.time() - t0


def replay_task(args):
    """One chunk of the 2026-11-12 final-flip run of the prototype, with the seed of surface.py."""
    d, p, c, arms = args
    return d, p, c, decode_chunk([SAVED_SEED, 2, d, int(round(p * 1e4)), c], d, SAVED_CHUNK, p, arms)


def versions():
    import scipy
    import pymatching
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "pymatching": pymatching.__version__}


def load(out, name):
    path = os.path.join(out, name)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def dump(out, name, obj):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, name), "w") as fh:
        json.dump(obj, fh, indent=1, default=float)


def projection(per_chunk, workers):
    """Core seconds and wall seconds of the full run from the timed seconds per chunk at each d."""
    core = sum(n / CHUNK * per_chunk[str(d)] for s in SETTINGS for d, n in s["shots"].items())
    return core, core / workers


def timing(out, workers):
    """One chunk per worker at each d, all workers busy, at setting B."""
    s_idx = 1
    p = SETTINGS[s_idx]["p"]
    arms = build_arms(C.sigma_for_flip(p))
    per_chunk, batch = {}, {}
    with Pool(workers) as pool:
        pool.map(task, [(s_idx, 3, c, 50, p, arms, STREAM_TIMING) for c in range(workers)], chunksize=1)
        for d in DISTANCES:
            t0 = time.time()
            res = pool.map(task, [(s_idx, d, c, CHUNK, p, arms, STREAM_TIMING) for c in range(workers)], chunksize=1)
            batch[str(d)] = time.time() - t0
            per_chunk[str(d)] = float(np.mean([r[4] for r in res]))
            print(f"surface_distance_scaling: d = {d}, {per_chunk[str(d)]:.1f} s per chunk of {CHUNK} shots, "
                  f"batch of {workers} in {batch[str(d)]:.1f} s", flush=True)
    core, wall = projection(per_chunk, workers)
    dump(out, "timing.json", {"workers": workers, "chunk": CHUNK, "stream": STREAM_TIMING,
                              "per_chunk_seconds": per_chunk, "batch_seconds": batch})
    print(f"surface_distance_scaling: projected {core:.0f} core seconds, {wall:.0f} s on {workers} workers")


def saved_final_flip():
    """Paired tallies of the 2026-11-12 final-flip run, keyed by (p, d), with the arm names used here."""
    if not os.path.exists(SAVED_FINAL_FLIP):
        return {}, []
    with open(SAVED_FINAL_FLIP) as fh:
        j = json.load(fh)
    names = [SAVED_MODES[m] for m in j["modes"]]
    return {(round(r["p"], 6), r["d"]): C.tally_from_json(r["tally"]) for r in j["bits"]}, names


def check(out, workers):
    """Independent shots at the anchor cell against the saved final-flip numbers."""
    s_idx, d, shots = CHECK["setting"], CHECK["d"], CHECK["shots"]
    p = SETTINGS[s_idx]["p"]
    arms = build_arms(C.sigma_for_flip(p))
    names = [a["name"] for a in arms]
    with Pool(workers) as pool:
        res = pool.map(task, [(s_idx, d, c, CHUNK, p, arms, STREAM_CHECK) for c in range(shots // CHUNK)], chunksize=1)
    t = C.merge([r[3] for r in res])
    saved, snames = saved_final_flip()
    ts = saved[(round(p, 6), d)]
    rows, ok = [], True
    for name in CHECK["arms"]:
        a, ase = C.rate(t, names.index(name))
        b, bse = C.rate(ts, snames.index(name))
        z = (a - b) / np.hypot(ase, bse)
        ok = ok and abs(z) <= CHECK["limit"]
        rows.append({"arm": name, "p_l": a, "se": ase, "saved_p_l": b, "saved_se": bse, "z": float(z)})
        print(f"surface_distance_scaling: check d = {d}, p = {p}, {name}: {a:.4f}+-{ase:.4f} against saved "
              f"{b:.4f}+-{bse:.4f}, z = {z:+.2f}")
    dump(out, "check.json", {"d": d, "p": p, "shots": t["n"], "saved_shots": ts["n"], "stream": STREAM_CHECK,
                             "limit": CHECK["limit"], "rows": rows, "passed": bool(ok)})
    print(f"surface_distance_scaling: check {'passed' if ok else 'FAILED'}")
    return ok


def replay(out, workers):
    """Decode the seed stream of the saved final-flip run with this script and compare the paired tallies
    count by count. Equal tallies mean the two pipelines are the same, so any difference between that
    run and this scan is sampling noise. Covers the saved cells of up to REPLAY_MAX_SHOTS shots."""
    saved, snames = saved_final_flip()
    cells = [(p, d) for s in SETTINGS for d in s["shots"] for p in [round(s["p"], 6)]
             if (p, d) in saved and saved[(p, d)]["n"] <= REPLAY_MAX_SHOTS]
    tasks = []
    for p, d in cells:
        arms = build_arms(C.sigma_for_flip(p), bits=(1, 2, 3))
        assert [a["name"] for a in arms] == snames
        tasks += [(d, p, c, arms) for c in range(saved[(p, d)]["n"] // SAVED_CHUNK)]
    tasks.sort(key=lambda a: -a[0])
    with Pool(workers) as pool:
        res = pool.map(replay_task, tasks, chunksize=1)
    rows, ok = [], True
    for p, d in cells:
        t = C.merge([r[3] for r in res if (r[1], r[0]) == (p, d)])
        ts = saved[(p, d)]
        same = t["n"] == ts["n"] and np.array_equal(t["k"], ts["k"][:len(snames)]) and \
            np.array_equal(t["x"], ts["x"][:len(snames), :len(snames)])
        ok = ok and same
        rows.append({"p": p, "d": d, "shots": t["n"], "k": t["k"].tolist(), "saved_k": ts["k"][:len(snames)].tolist(),
                     "identical": bool(same)})
        print(f"surface_distance_scaling: replay p = {p}, d = {d}, {t['n']} shots: failures {t['k'].tolist()} "
              f"against saved {ts['k'][:len(snames)].tolist()}, paired tally {'identical' if same else 'DIFFERENT'}")
    dump(out, "replay.json", {"saved_seed": SAVED_SEED, "arms": snames, "rows": rows, "identical": bool(ok)})
    return ok


def run(out, smoke, workers):
    t0 = time.time()
    settings, tasks = [], []
    for s_idx, s in enumerate(SETTINGS):
        sigma = C.sigma_for_flip(s["p"])
        arms = build_arms(sigma)
        chunk = 500 if smoke else CHUNK
        shots = {d: (2 * chunk if smoke else n) for d, n in s["shots"].items()}
        settings.append({"name": s["name"], "p": s["p"], "sigma": sigma, "arms": arms, "shots": shots, "chunk": chunk})
        for d, n in shots.items():
            assert n % chunk == 0
            tasks += [(s_idx, d, c, chunk, s["p"], arms, STREAM_EVAL) for c in range(n // chunk)]
    tasks.sort(key=lambda a: -a[1])
    print(f"surface_distance_scaling: {len(tasks)} tasks on {workers} workers", flush=True)
    res = {}
    with Pool(workers) as pool:
        for i, (s_idx, d, c, t, sec) in enumerate(pool.imap_unordered(task, tasks)):
            res.setdefault((s_idx, d), []).append((c, t, sec))
            if (i + 1) % max(1, len(tasks) // 20) == 0:
                print(f"surface_distance_scaling: {i + 1}/{len(tasks)} tasks, {time.time() - t0:.0f} s", flush=True)
    for s_idx, s in enumerate(settings):
        s["cells"] = []
        for d in s["shots"]:
            parts = sorted(res[(s_idx, d)], key=lambda a: a[0])
            assert [a[0] for a in parts] == list(range(len(parts)))
            s["cells"].append({"d": d, "tally": C.tally_to_json(C.merge([a[1] for a in parts])),
                               "chunk_k": [a[1]["k"].tolist() for a in parts],
                               "chunk_n": [a[1]["n"] for a in parts],
                               "task_seconds": float(sum(a[2] for a in parts))})
    meta = {"seed": SEED, "stream": STREAM_EVAL, "model": MODEL, "workers": workers, "smoke": smoke,
            "seconds": time.time() - t0, "versions": versions(), "timing": load(out, "timing.json"),
            "check": load(out, "check.json")}
    if meta["timing"] and not smoke:
        core, wall = projection(meta["timing"]["per_chunk_seconds"], workers)
        meta["projected_core_seconds"], meta["projected_wall_seconds"] = core, wall
    dump(out, "raw.json", {"meta": meta, "settings": settings})
    print(f"surface_distance_scaling: wrote {os.path.join(out, 'raw.json')}, {time.time() - t0:.0f} s")


# ------------------------------------------------------------------ analysis
def linear_fit(ds, y, se):
    """Weighted line y = slope d + intercept with its covariance, chi-square, and where it meets ln(tol)."""
    ok = np.isfinite(y) & np.isfinite(se) & (se > 0)
    if ok.sum() < 2:
        return None
    (m, b), cov = np.polyfit(ds[ok], y[ok], 1, w=1 / se[ok], cov="unscaled")
    fit = {"slope_per_d": float(m), "slope_se": float(np.sqrt(cov[0, 0])), "intercept": float(b),
           "intercept_se": float(np.sqrt(cov[1, 1])), "points": int(ok.sum()),
           "chi2": float(np.sum(((y[ok] - m * ds[ok] - b) / se[ok]) ** 2)), "dof": int(ok.sum() - 2), "crossing": {}}
    for tol in TOLERANCES:
        if m > 0:
            dx = (np.log(tol) - b) / m
            var = (cov[1, 1] + dx ** 2 * cov[0, 0] + 2 * dx * cov[0, 1]) / m ** 2
            fit["crossing"][str(tol)] = {"d": float(dx), "se": float(np.sqrt(max(var, 0.0)))}
        else:
            fit["crossing"][str(tol)] = None
    return fit


def analyze(out):
    raw = load(out, "raw.json")
    saved, snames = saved_final_flip()
    summary = {"meta": raw["meta"], "settings": []}
    for s in raw["settings"]:
        arms = s["arms"]
        names = [a["name"] for a in arms]
        ic = names.index("cont")
        bits = [a["bits"] for a in arms if a["family"] == "mi"]
        cells, cross = [], []
        for cell in s["cells"]:
            t = C.tally_from_json(cell["tally"])
            rows = {}
            for j, a in enumerate(arms):
                p_l, se = C.rate(t, j)
                r, rse = DS.ratio(t, j, ic)
                interval = ratio_stats(t['n'], t['k'][j], t['k'][ic], t['x'][j, ic], identical=j == ic)
                good = np.isfinite(r) and r > 0
                rows[a["name"]] = {"k": int(t["k"][j]), "p_l": p_l, "se": se, "ratio": r, "ratio_se": rse,
                                   "ratio_lower_95": interval['lower_95'], "ratio_upper_95": interval['upper_95'],
                                   "ln_ratio": float(np.log(r)) if good else np.nan,
                                   "ln_ratio_se": rse / r if good else np.nan}
            need = {}
            for tol in TOLERANCES:
                cls = []
                for b in bits:
                    rr = rows[f"mi{b}"]
                    cls.append(classify(rr['ratio_lower_95'], rr['ratio_upper_95'], tol))
                needed = next((b for i, b in enumerate(bits) if all(c == "within" for c in cls[i:])), None)
                point = next((b for b in bits if rows[f"mi{b}"]["ratio"] <= tol), None)
                need[str(tol)] = {"classes": cls, "bits_needed": needed, "point_estimate": point}
            cells.append({"d": cell["d"], "shots": t["n"], "arms": rows, "bits_needed": need})
            ts = saved.get((round(s["p"], 6), cell["d"]))
            if ts is not None:
                for name in snames:
                    a, b = rows[name], {}
                    b["p_l"], b["se"] = C.rate(ts, snames.index(name))
                    b["ratio"], b["ratio_se"] = DS.ratio(ts, snames.index(name), snames.index("cont"))
                    zr = (a["ratio"] - b["ratio"]) / np.hypot(a["ratio_se"], b["ratio_se"]) if name != "cont" else 0.0
                    cross.append({"d": cell["d"], "arm": name, "saved_shots": ts["n"], "p_l": a["p_l"], "se": a["se"],
                                  "saved_p_l": b["p_l"], "saved_se": b["se"],
                                  "z_p_l": float((a["p_l"] - b["p_l"]) / np.hypot(a["se"], b["se"])),
                                  "ratio": a["ratio"], "ratio_se": a["ratio_se"], "saved_ratio": b["ratio"],
                                  "saved_ratio_se": b["ratio_se"], "z_ratio": float(zr)})
        ds = np.array([c["d"] for c in cells], float)
        growth = {}
        for name in names:
            if name == "cont":
                continue
            fit = linear_fit(ds, np.array([c["arms"][name]["ln_ratio"] for c in cells]),
                             np.array([c["arms"][name]["ln_ratio_se"] for c in cells]))
            if fit:
                growth[name] = fit
        summary["settings"].append({"name": s["name"], "p": s["p"], "sigma": s["sigma"],
                                    "arms": [{k: a[k] for k in ("name", "family", "bits", "thr", "llr", "mi")} for a in arms],
                                    "cells": cells, "growth": growth, "cross_check": cross})
    if os.path.exists(SAVED_REPETITION):
        with open(SAVED_REPETITION) as fh:
            rep = json.load(fh)
        summary["repetition_growth"] = [{"name": s["name"], "p": s["p"], "sigma": s["sigma"],
                                         "growth": {k: v for k, v in s["growth"].items() if not k.startswith("z")}}
                                        for s in rep["settings"]]
    summary["replay"] = load(out, "replay.json")
    dump(out, "summary.json", summary)
    write_text(summary, out)
    write_csv(summary, out)
    draw(summary, out)
    print(f"surface_distance_scaling: wrote summary.json, summary.txt, ratios.csv, figure.png in {out}")


def write_csv(summary, out):
    """One row per setting, distance and arm, for plots that put another code beside the surface code."""
    rows = ["setting,p,d,shots,arm,reliability_bits,p_l,p_l_se,ratio_to_cont,ratio_se,ratio_lower_95,ratio_upper_95,classification_1p05"]
    for s in summary["settings"]:
        bits = {a["name"]: a["bits"] for a in s["arms"]}
        for cell in s["cells"]:
            for name, r in cell["arms"].items():
                b = "" if name == "cont" else bits[name]
                rows.append(f"{s['name']},{s['p']},{cell['d']},{cell['shots']},{name},{b},"
                            f"{r['p_l']:.6f},{r['se']:.6f},{r['ratio']:.4f},{r['ratio_se']:.4f},"
                            f"{r['ratio_lower_95']:.6f},{r['ratio_upper_95']:.6f},"
                            f"{classify(r['ratio_lower_95'], r['ratio_upper_95'])}")
    with open(os.path.join(out, "ratios.csv"), "w") as fh:
        fh.write("\n".join(rows) + "\n")


def write_text(summary, out):
    L = []
    w = L.append
    m = summary["meta"]
    w("Readout quantizers against code distance, surface code, matching")
    w(f"Model: {m['model']}. Seed root {m['seed']}, chunk c of a cell seeded with [{m['seed']}, {m['stream']}, d, setting, c]. "
      "Errors are one standard error; ratios are paired.")
    w("")
    for s in summary["settings"]:
        names = [a["name"] for a in s["arms"] if a["name"] != "cont"]
        w(f"Setting {s['name']}: p = {s['p']}, sigma = {s['sigma']:.4f}, hard readout flip probability {s['p']}")
        w("  arm     thresholds on |y|" + " " * 86 + "MI")
        for a in s["arms"]:
            thr = "" if a["thr"] is None else " ".join(f"{v:.3f}" for v in a["thr"])
            w(f"  {a['name']:6s}  {thr:101s}  {a['mi']:.5f}")
        w("")
        w("  P_L")
        w("   d   shots   " + "".join(f"{n:20s}" for n in names + ["cont"]))
        for c in s["cells"]:
            w(f"  {c['d']:2d}  {c['shots']:7d}  " + "  ".join(
                f"{c['arms'][n]['p_l']:.6f}+-{c['arms'][n]['se']:.6f}" for n in names + ["cont"]))
        w("")
        w("  Ratio to continuous readout, P_L(arm) / P_L(cont)")
        w("   d   shots   " + "".join(f"{n:16s}" for n in names))
        for c in s["cells"]:
            w(f"  {c['d']:2d}  {c['shots']:7d}  " + "  ".join(
                f"{c['arms'][n]['ratio']:.4f}+-{c['arms'][n]['ratio_se']:.4f}" for n in names))
        w("")
        w("  Growth of ln(P_b/P_cont) with d, weighted linear fit; d where the fitted line meets 1.05")
        for k, g in s["growth"].items():
            x = g["crossing"]["1.05"]
            meet = "slope not positive" if x is None else f"d = {x['d']:.1f} +- {x['se']:.1f}"
            w(f"  {k:5s} slope {g['slope_per_d']:+.5f} +- {g['slope_se']:.5f} per unit d, intercept "
              f"{g['intercept']:+.4f} +- {g['intercept_se']:.4f}, chi2 {g['chi2']:.1f} on {g['dof']} dof, {meet}")
        w("")
        w("  Reliability bits needed for P_b/P_cont within the tolerance, 95 percent interval per b")
        for c in s["cells"]:
            w(f"  d={c['d']:2d}  " + "   ".join(
                f"{tol}: {v['bits_needed'] if v['bits_needed'] else 'not reached'} "
                f"(point {v['point_estimate'] or '>4'}; " + " ".join(v["classes"]) + ")"
                for tol, v in c["bits_needed"].items()))
        w("")
        if s["cross_check"]:
            w("  Against the 2026-11-12 final-flip run of the prototype, independent shots, same model")
            w("   d  arm   saved shots  this P_L            saved P_L           z      this ratio      saved ratio     z")
            for r in s["cross_check"]:
                w(f"  {r['d']:2d}  {r['arm']:5s} {r['saved_shots']:9d}    {r['p_l']:.6f}+-{r['se']:.6f}  "
                  f"{r['saved_p_l']:.6f}+-{r['saved_se']:.6f}  {r['z_p_l']:+5.1f}  "
                  f"{r['ratio']:.4f}+-{r['ratio_se']:.4f}  {r['saved_ratio']:.4f}+-{r['saved_ratio_se']:.4f}  {r['z_ratio']:+5.1f}")
            zs = [abs(r["z_p_l"]) for r in s["cross_check"]] + [abs(r["z_ratio"]) for r in s["cross_check"] if r["arm"] != "cont"]
            w(f"  {sum(z > 2 for z in zs)} of {len(zs)} comparisons differ by more than 2 standard errors. "
              "The arms of a cell share shots, so the z scores within a cell move together.")
            w("")
    if summary.get("repetition_growth"):
        w("Slope of ln(P_b/P_cont) per unit d beside the repetition memory with exact ML of 2026-11-12")
        cols = [(f"surface {s['name']}, p = {s['p']}", s["growth"]) for s in summary["settings"]] + \
               [(f"repetition {s['name']}, p = {s['p']}", s["growth"]) for s in summary["repetition_growth"]]
        w("  arm    " + "".join(f"{c[0]:26s}" for c in cols))
        for name in [a["name"] for a in summary["settings"][0]["arms"] if a["name"] != "cont"]:
            w(f"  {name:5s}  " + "".join(
                (f"{g[name]['slope_per_d']:+.5f} +- {g[name]['slope_se']:.5f}" if name in g else "not run").ljust(26)
                for _, g in cols))
        w("")
    if summary.get("replay"):
        r = summary["replay"]
        w(f"Replay of the saved final-flip run through this script, seed root {r['saved_seed']} of surface.py: " + ", ".join(
            f"p = {x['p']}, d = {x['d']}, {x['shots']} shots {'identical' if x['identical'] else 'DIFFERENT'}"
            for x in r["rows"]) + ". Identical means every failure count and every paired count of the saved tally "
          "is reproduced, so the difference in the cross-check tables is sampling noise of the saved cells.")
    if m.get("check"):
        k = m["check"]
        w(f"Check before the run at d = {k['d']}, p = {k['p']}, {k['shots']} shots on stream {k['stream']}: " + ", ".join(
            f"{r['arm']} {r['p_l']:.4f}+-{r['se']:.4f} against {r['saved_p_l']:.4f}+-{r['saved_se']:.4f} (z {r['z']:+.2f})"
            for r in k["rows"]) + f". Limit {k['limit']} standard errors, {'passed' if k['passed'] else 'FAILED'}.")
    if m.get("timing"):
        t = m["timing"]
        w("Timing before the run, one chunk per worker at each d: " + ", ".join(
            f"d = {d}: {v:.1f} s" for d, v in t["per_chunk_seconds"].items()) + f" per chunk of {t['chunk']} shots.")
    if m.get("projected_wall_seconds"):
        w(f"Projected wall time {m['projected_wall_seconds']:.0f} s on {m['workers']} workers, "
          f"{m['projected_core_seconds']:.0f} core seconds.")
    w(f"Runtime {m['seconds']:.0f} s on {m['workers']} workers. Versions: " +
      ", ".join(f"{k} {v}" for k, v in m["versions"].items()))
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def draw(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#8a8984"
    RAMP = {1: "#0d366b", 2: "#1c5cab", 3: "#5598e7", 4: "#9cc3f5"}
    MARK = {"hard": "o", "mi1": "s", "mi2": "^", "mi3": "D", "mi4": "v"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), facecolor="white")
    for col, s in enumerate(summary["settings"][:2]):
        a = ax[col]
        ds = np.array([c["d"] for c in s["cells"]], float)
        for arm in s["arms"]:
            name = arm["name"]
            if name == "cont":
                continue
            r = np.array([c["arms"][name]["ratio"] for c in s["cells"]])
            lower = np.array([c["arms"][name]["ratio_lower_95"] for c in s["cells"]])
            upper = np.array([c["arms"][name]["ratio_upper_95"] for c in s["cells"]])
            y = np.where(r > 1, r - 1, np.nan)
            lo = np.minimum(r - lower, 0.999 * y)
            color = INK if name == "hard" else RAMP[arm["bits"]]
            a.errorbar(ds, y, yerr=[lo, upper - r], color=color, marker=MARK[name], ms=6, lw=1.8, capsize=2,
                       mec="white", mew=0.8, label="hard" if name == "hard" else f"{arm['bits']} bit" + "s" * (arm["bits"] > 1))
        a.axhline(0.05, color=MUTED, ls=":", lw=1)
        a.text(ds[-1] + 0.25, 0.05, "1.05", color=MUTED, va="center", fontsize=9)
        a.set_yscale("log")
        a.set_ylim(1e-3, 8)
        a.set_xlim(ds[0] - 0.5, ds[-1] + 0.9)
        a.set_xticks(ds)
        a.set_xlabel("distance d")
        a.set_ylabel("$P_L(b)/P_L$(cont) - 1, paired 95% intervals")
        a.set_title(f"({'ab'[col]}) Penalty against distance, surface code, p = {s['p']}", fontsize=11, pad=26)
        a.grid(alpha=0.25, which="both")
        a.legend(frameon=False, fontsize=8.5, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    c = ax[2]
    order = [a["name"] for a in summary["settings"][0]["arms"] if a["name"] != "cont"]
    series = [(f"surface, p = {s['p']}", s["growth"], BLUE, i == 0) for i, s in enumerate(summary["settings"])]
    series += [(f"repetition, exact ML, p = {s['p']}", s["growth"], ORANGE, i == 0)
               for i, s in enumerate(summary.get("repetition_growth", []))]
    for k, (label, g, color, filled) in enumerate(series):
        xs = [i + 0.12 * (k - (len(series) - 1) / 2) for i, n in enumerate(order) if n in g and g[n]["slope_per_d"] > 0]
        sl = np.array([g[n]["slope_per_d"] for n in order if n in g and g[n]["slope_per_d"] > 0])
        se = np.array([g[n]["slope_se"] for n in order if n in g and g[n]["slope_per_d"] > 0])
        c.errorbar(xs, sl, yerr=[np.minimum(2 * se, 0.999 * sl), 2 * se], color=color, marker="o" if filled else "s",
                   mfc=color if filled else "white", ms=6, lw=0, elinewidth=1.4, capsize=2, label=label)
    c.set_yscale("log")
    c.set_ylim(2e-4, 0.5)
    c.set_xticks(range(len(order)))
    c.set_xticklabels(["hard"] + [f"{n[2:]} bit" + "s" * (n != "mi1") for n in order[1:]])
    c.set_ylabel("slope of ln($P_L(b)/P_L$(cont)) per unit d, 2 SE bars")
    c.set_title("(c) Growth rate of the penalty, slopes at or below zero not drawn", fontsize=11, pad=26)
    c.grid(alpha=0.25, which="both")
    c.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figure.png"), dpi=150, facecolor="white")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["timing", "check", "replay", "run", "analyze"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.cmd == "timing":
        timing(args.out, C.WORKERS)
    elif args.cmd == "check":
        sys.exit(0 if check(args.out, C.WORKERS) else 1)
    elif args.cmd == "replay":
        sys.exit(0 if replay(args.out, C.WORKERS) else 1)
    elif args.cmd == "run":
        run(args.out, args.smoke, C.WORKERS)
    else:
        analyze(args.out)


if __name__ == "__main__":
    main()
