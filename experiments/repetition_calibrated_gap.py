"""Matching against exact ML on the repetition memory, for the calibrated readout families.

Each chunk is sampled once and decoded by the trellis and by matching, so the gap between
decoders is paired. Seeds follow experiments/calibrated_readout.py:
[20261110, 2, distance, noise index, chunk]. The formal run turns on the final flip layer.
The replay command turns it off and checks exact-ML failure counts against the member A pilot.

Usage, from the repository root:
  python experiments/repetition_calibrated_gap.py replay [--workers N]
  python experiments/repetition_calibrated_gap.py run [--sigma 0.5|0.6|0.7] [--out DIR] [--smoke] [--no-final-flip]
  python experiments/repetition_calibrated_gap.py analyze [--out DIR]
  python experiments/repetition_calibrated_gap.py compare
RBD_WORKERS sets the worker count.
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
from readout_quantization import build_readout

ROOT_SEED = 20261110
CODE_ID = 2
P = 0.06
SIGMA = 0.6
NOISE = (0.5, 0.6, 0.7)
DISTANCES = (5, 7, 9)
BITS = (1, 2, 3)
FAMILIES = ("ur", "uc", "pg", "pz", "pc", "us", "mi")
CHUNK = 20_000
FULL_CHUNKS = 10
REPLAY_CHUNKS = 6
REPLAY = os.path.join(ROOT, "results", "member-a", "repetition-d7-s06-b2.json")
DEFAULT_OUT = os.path.join(ROOT, "results", "repetition-calibrated-gap")
SIGMA_OUT = {
    0.5: os.path.join(ROOT, "results", "repetition-calibrated-gap-s05"),
    0.6: DEFAULT_OUT,
    0.7: os.path.join(ROOT, "results", "repetition-calibrated-gap-s07"),
}
CALIBRATED = ("hard", "cont", "uc", "pc", "us", "mi")
MISMATCHED = ("ur", "pg", "pz")


def arm_names(bits):
    return ["hard", "cont"] + [f"{family}{bits}" for family in FAMILIES]


def family_of(name):
    if name in ("hard", "cont"):
        return name
    return name.rstrip("0123456789")


def parse_sigma(value):
    key = f"{float(value):.1f}"
    for sigma in NOISE:
        if f"{sigma:.1f}" == key:
            return sigma
    raise argparse.ArgumentTypeError("sigma must be 0.5, 0.6, or 0.7")


def seed_for(d, sigma, chunk):
    return [ROOT_SEED, CODE_ID, d, NOISE.index(parse_sigma(sigma)), chunk]


def build_arms(sigma, bits):
    return [build_readout(sigma, name) for name in arm_names(bits)]


def decode_pair(d, p, sigma, shots, seed, arms, final_flip=True, ml_only=False):
    """Decode one sample with exact ML and, unless ml_only, matching.

    Columns are ML for every arm, then matching for every arm. The seed draws only the sample.
    """
    HZ, logical = C.repetition_memory_code(d)
    rng = np.random.default_rng(seed)
    _, y, final, detector, truth = C.sample(rng, HZ, logical, d, p, sigma, shots, final_flip=final_flip)
    H = F = data_weight = None
    if not ml_only:
        H, F = C.spacetime(HZ, logical, d, final_flip=final_flip)
        data_weight = float(np.log((1 - p) / p))
    narm = len(arms)
    width = narm if ml_only else 2 * narm
    fails = np.zeros((shots, width), bool)
    checks, qubits = HZ.shape
    batch = max(16, (1 << 15) >> d)
    for j, arm in enumerate(arms):
        llr = arm.signed_llr(y)
        ml = C.trellis_ml(d, p, llr, final, chunk=batch, final_flip=final_flip) > 0
        fails[:, j] = ml != truth
        if ml_only:
            continue
        if arm.name == "hard":
            pred = C.matching_fixed(H, F, data_weight, float(arm.weights[0]), d, qubits, checks).decode_batch(detector)[:, 0]
        else:
            pred = C.matching_per_shot(H, F, data_weight, np.abs(llr).reshape(shots, -1), detector)
        if len(pred) != shots:
            raise RuntimeError(f"matching returned {len(pred)} predictions for {shots} shots")
        fails[:, narm + j] = pred != truth
    return fails


def task(args):
    d, bits, c, shots, sigma, final_flip, ml_only, arms = args
    t0 = time.perf_counter()
    fails = decode_pair(d, P, sigma, shots, seed_for(d, sigma, c), arms, final_flip=final_flip, ml_only=ml_only)
    return d, bits, c, C.tally(fails), time.perf_counter() - t0


def run(out, smoke, final_flip, workers, sigma, cells=None):
    t0 = time.time()
    chosen = list(CELLS if cells is None else cells)
    nchunks = 1 if smoke else FULL_CHUNKS
    tasks = []
    arm_cache = {}
    for d, bits in chosen:
        arm_cache[bits] = arm_cache.get(bits) or build_arms(sigma, bits)
        for c in range(nchunks):
            tasks.append((d, bits, c, CHUNK, sigma, final_flip, False, arm_cache[bits]))
    tasks.sort(key=lambda a: -a[0])
    print(f"repetition_calibrated_gap: {len(tasks)} tasks on {workers} workers, "
          f"sigma={sigma}, smoke={smoke}, final_flip={final_flip}", flush=True)
    res = {}
    with Pool(workers) as pool:
        for i, (d, bits, c, tally, secs) in enumerate(pool.imap_unordered(task, tasks)):
            res.setdefault((d, bits), []).append((c, tally, secs))
            if (i + 1) % max(1, len(tasks) // 20) == 0 or i + 1 == len(tasks):
                print(f"repetition_calibrated_gap: {i + 1}/{len(tasks)} tasks, {time.time() - t0:.0f} s", flush=True)
    cells_out = []
    for d, bits in chosen:
        parts = sorted(res[(d, bits)], key=lambda a: a[0])
        cells_out.append({"d": d, "bits": bits, "arms": arm_names(bits),
                          "tally": C.tally_to_json(C.merge([a[1] for a in parts])),
                          "cpu_seconds": float(sum(a[2] for a in parts))})
    wall = time.time() - t0
    meta = {"seed": ROOT_SEED, "p": P, "sigma": sigma, "final_flip": final_flip, "chunk": CHUNK,
            "chunks": nchunks, "smoke": smoke, "workers": workers, "seconds": wall,
            "model": "repetition memory, T = d noisy rounds; both decoders on the same shots",
            "arm_order": "ML columns, then matching columns, for hard, cont, ur, uc, pg, pz, pc, us, mi",
            "versions": versions()}
    if smoke:
        meta["projection"] = projection(cells_out, workers, wall)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "raw.json"), "w") as fh:
        json.dump({"meta": meta, "cells": cells_out}, fh, indent=1)
    print(f"repetition_calibrated_gap: wrote {os.path.join(out, 'raw.json')}, {wall:.0f} s", flush=True)
    if smoke:
        proj = meta["projection"]
        print(f"repetition_calibrated_gap: projected full wall {proj['wall_hours']:.2f} h "
              f"({proj['cpu_hours']:.2f} cpu-h on {workers} workers)", flush=True)


CELLS = tuple((d, bits) for d in DISTANCES for bits in BITS)


def projection(cells, workers, wall):
    cpu = sum(cell["cpu_seconds"] * (FULL_CHUNKS / max(cell["tally"]["n"] / CHUNK, 1)) for cell in cells)
    return {"cpu_hours": cpu / 3600, "wall_hours": cpu / workers / 3600, "smoke_wall_seconds": wall}


def versions():
    import scipy
    import pymatching
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "pymatching": pymatching.__version__}


def replay(workers):
    """Exact ML at d = 7, 2 bits, 6 chunks, no final flip, against the member A pilot."""
    bits, d = 2, 7
    arms = build_arms(SIGMA, bits)
    tasks = [(d, bits, c, CHUNK, SIGMA, False, True, arms) for c in range(REPLAY_CHUNKS)]
    print(f"replay: {REPLAY_CHUNKS} ML chunks on {workers} workers", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        parts = pool.map(task, tasks)
    tally = C.merge([part[3] for part in sorted(parts, key=lambda a: a[2])])
    with open(REPLAY) as fh:
        ref = json.load(fh)
    names = arm_names(bits)
    mismatches = []
    for j, name in enumerate(names):
        got = int(tally["k"][j])
        expected = int(ref["arms"][name]["failures"])
        if got != expected:
            mismatches.append((name, got, expected))
        print(f"replay: {name:4s} {got:6d} against {expected:6d}", flush=True)
    print(f"replay: {time.time() - t0:.0f} s, n={tally['n']}", flush=True)
    if mismatches:
        raise SystemExit(f"replay mismatch: {mismatches}")
    print("replay: exact ML failure counts match the member A pilot")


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
    if int(ok.sum()) < 2:
        return None
    (slope, intercept), cov = np.polyfit(ds[ok], yy[ok], 1, w=1 / ss[ok], cov="unscaled")
    return {"slope_per_d": float(slope), "slope_se": float(np.sqrt(cov[0, 0])), "intercept": float(intercept)}


def cell_rows(cell):
    t = C.tally_from_json(cell["tally"])
    names = cell["arms"]
    narm = len(names)
    rows = {}
    for j, name in enumerate(names):
        p_ml, se_ml = C.rate(t, j)
        p_mw, se_mw = C.rate(t, narm + j)
        diff, dse = C.diff(t, narm + j, j)
        rel, rse = ratio(t, narm + j, j)
        rows[name] = {"p_ml": p_ml, "se_ml": se_ml, "p_mw": p_mw, "se_mw": se_mw,
                      "algo_diff": diff, "algo_se": dse, "algo_ratio": rel, "algo_ratio_se": rse,
                      "ln_algo_ratio": float(np.log(rel)) if rel > 0 else float("nan"),
                      "ln_algo_ratio_se": rse / rel if rel > 0 else float("nan"),
                      "family": family_of(name),
                      "calibrated": family_of(name) in CALIBRATED}
    return rows


def analyze(out):
    with open(os.path.join(out, "raw.json")) as fh:
        raw = json.load(fh)
    cells = []
    for cell in raw["cells"]:
        cells.append({"d": cell["d"], "bits": cell["bits"], "shots": cell["tally"]["n"],
                      "arms": cell_rows(cell)})
    growth = {}
    for key, selector in (("hard", lambda c: c["arms"]["hard"] if c["bits"] == 1 else None),
                          ("mi1", lambda c: c["arms"].get("mi1")),
                          ("mi2", lambda c: c["arms"].get("mi2")),
                          ("mi3", lambda c: c["arms"].get("mi3"))):
        picked = [(c["d"], row) for c in cells if (row := selector(c)) is not None]
        growth[key] = fit_slope(np.array([d for d, _ in picked], float),
                                np.array([row["ln_algo_ratio"] for _, row in picked]),
                                np.array([row["ln_algo_ratio_se"] for _, row in picked]))
    summary = {"meta": raw["meta"], "cells": cells, "growth": growth}
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    write_text(summary, out)
    draw(summary, out)
    print(f"repetition_calibrated_gap: wrote summary.json, summary.txt, figure.png in {out}")


def write_text(summary, out):
    lines = []
    w = lines.append
    meta = summary["meta"]
    w("Matching against exact ML, calibrated readout families, repetition memory")
    w(f"Model: {meta['model']}. p = {meta['p']}, sigma = {meta['sigma']}, final_flip = {meta['final_flip']}.")
    w(f"Seed prefix [{ROOT_SEED}, {CODE_ID}, d, noise index, chunk]. {meta['arm_order']}.")
    w("The decoder gap is P(matching) - P(ML) on the same shots. ur, pg and pz hand the trellis a")
    w("rounded probability, so those rows are not exact for the true channel and are listed apart.")
    w("")
    w("   d  bits  shots  arm   P_ML                 P_matching           matching-ML          matching/ML")
    for cell in summary["cells"]:
        for name in ["hard", "cont"] + [f"{family}{cell['bits']}" for family in FAMILIES]:
            arm = cell["arms"][name]
            mark = "" if arm["calibrated"] else " rounded-q"
            w(f"  {cell['d']:2d}  {cell['bits']:4d}  {cell['shots']:6d}  {name:4s}  "
              f"{arm['p_ml']:.6f}+-{arm['se_ml']:.6f}  {arm['p_mw']:.6f}+-{arm['se_mw']:.6f}  "
              f"{arm['algo_diff']:+.6f}+-{arm['algo_se']:.6f}  "
              f"{arm['algo_ratio']:.4f}+-{arm['algo_ratio_se']:.4f}{mark}")
    w("")
    w("Growth of ln(matching/ML) per unit of d, weighted linear fit. hard and mi1 use the 1-bit cells;")
    w("mi2 and mi3 use their own bit depth. hard and cont share shots across bit depths.")
    for key, fit in summary["growth"].items():
        if fit is None:
            w(f"  {key:4s}  not fitted")
        else:
            w(f"  {key:4s}  slope {fit['slope_per_d']:+.5f} +- {fit['slope_se']:.5f}")
    w("")
    w(claim(summary))
    w("")
    w(f"Runtime {meta['seconds']:.0f} s on {meta['workers']} workers. Versions: " +
      ", ".join(f"{k} {v}" for k, v in meta["versions"].items()))
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def claim(summary):
    hard = summary["growth"]["hard"]
    mi1 = summary["growth"]["mi1"]
    ratios = [c["arms"]["mi1"]["algo_ratio"] for c in summary["cells"] if "mi1" in c["arms"]]
    if not ratios or hard is None or mi1 is None:
        return "A slope is missing, so the distance trend is not stated."
    text = (f"mi1 matching/ML spans {min(ratios):.3f} to {max(ratios):.3f}. "
            f"Hard-readout ln(matching/ML) slope {hard['slope_per_d']:+.4f} +- {hard['slope_se']:.4f} per unit d. "
            f"mi1 slope {mi1['slope_per_d']:+.4f} +- {mi1['slope_se']:.4f}.")
    if hard["slope_per_d"] > 2 * hard["slope_se"]:
        text += " The hard-readout decoder gap rises with distance."
    elif hard["slope_per_d"] < -2 * hard["slope_se"]:
        text += " The hard-readout decoder gap falls with distance."
    else:
        text += " The hard-readout decoder gap has no resolved slope against distance."
    return text


def draw(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"hard": "#0b0b0b", "mi1": "#1b4a85", "mi2": "#2a78d6", "mi3": "#86b3e8", "cont": "#8a8984"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor="white")
    for key, color in colors.items():
        rows = []
        for cell in summary["cells"]:
            if key in cell["arms"] and (key in ("mi1", "mi2", "mi3") or cell["bits"] == 1):
                rows.append((cell["d"], cell["arms"][key]))
        if not rows:
            continue
        ds = [d for d, _ in rows]
        r = np.array([row["algo_ratio"] for _, row in rows])
        e = np.array([row["algo_ratio_se"] for _, row in rows])
        ax.errorbar(ds, r, yerr=2 * e, color=color, marker="o", ms=5, lw=1.8, capsize=2, label=key)
    ax.axhline(1.0, color="#8a8984", ls=":", lw=1)
    ax.set_xlabel("distance d")
    ax.set_ylabel("P(matching) / P(ML), 2 SE")
    ax.set_title(f"Decoder gap, sigma = {summary['meta']['sigma']}, final flip")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figure.png"), dpi=150, facecolor="white")


def compare_sigmas():
    """Line up the hard and one-bit decoder gaps from the three saved readout noises."""
    lines = ["Hard readout and mi1 matching/ML across readout noise. p = 0.06, final flip on.",
             "Ratios are paired. Slopes are ln(matching/ML) per unit of d.",
             "ur, pg and pz stay out of this comparison.", ""]
    lines.append("  sigma   d   hard matching/ML      mi1 matching/ML")
    summaries = []
    for sigma in NOISE:
        path = os.path.join(SIGMA_OUT[sigma], "summary.json")
        with open(path) as fh:
            summary = json.load(fh)
        summaries.append(summary)
        for cell in summary["cells"]:
            if cell["bits"] != 1:
                continue
            hard, mi1 = cell["arms"]["hard"], cell["arms"]["mi1"]
            lines.append(f"  {sigma:.1f}   {cell['d']:2d}   "
                         f"{hard['algo_ratio']:.4f}+-{hard['algo_ratio_se']:.4f}   "
                         f"{mi1['algo_ratio']:.4f}+-{mi1['algo_ratio_se']:.4f}")
    lines.append("")
    lines.append("  sigma   hard slope                 mi1 slope                  mi1 span")
    for summary in summaries:
        hard, mi1 = summary["growth"]["hard"], summary["growth"]["mi1"]
        ratios = [c["arms"]["mi1"]["algo_ratio"] for c in summary["cells"] if c["bits"] == 1]
        lines.append(f"  {summary['meta']['sigma']:.1f}   "
                     f"{hard['slope_per_d']:+.5f}+-{hard['slope_se']:.5f}   "
                     f"{mi1['slope_per_d']:+.5f}+-{mi1['slope_se']:.5f}   "
                     f"{min(ratios):.3f} to {max(ratios):.3f}")
    lines.append("")
    for summary in summaries:
        lines.append(claim(summary) + f" sigma = {summary['meta']['sigma']:.1f}.")
    path = os.path.join(DEFAULT_OUT, "compare-sigmas.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"repetition_calibrated_gap: wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=("run", "analyze", "replay", "compare"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--sigma", type=parse_sigma, default=SIGMA)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--final-flip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workers", type=int, default=C.WORKERS)
    args = parser.parse_args()
    if args.cmd == "replay":
        replay(args.workers)
    elif args.cmd == "compare":
        compare_sigmas()
    elif args.cmd == "run":
        run(args.out or SIGMA_OUT[args.sigma], args.smoke, args.final_flip, args.workers, args.sigma)
    else:
        analyze(args.out or SIGMA_OUT[args.sigma])


if __name__ == "__main__":
    main()
