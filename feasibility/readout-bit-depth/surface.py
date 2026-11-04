"""Surface code under phenomenological noise with quantized analog readout, decoded by matching.

Part 1, hard-readout threshold: d = 3, 5, 7, 9, 11, p from 0.026 to 0.034, one fixed matching graph
per point, crossings of neighbouring d fitted by weighted quadratics with a parametric bootstrap.
Part 2, readout bit sweep: d = 3, 5, 7, 9 and p = 0.025, 0.03, 0.035. Every shot is decoded five
times, with hard, 1-bit, 2-bit, 3-bit and continuous readout, so all comparisons are paired.
At d = 7, p = 0.03 the same shots are also decoded with the uniform truncation baseline of
arXiv 2411.16228 for 1 to 8 bits. Joint failure-pattern counts are kept per cell,
so shares that combine modes can be bootstrapped with the pairing intact.
Writes out/surface.json.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

SEED = 20261102
THR_D = [3, 5, 7, 9, 11]
THR_P = [0.026, 0.028, 0.030, 0.032, 0.034]
THR_SHOTS = {11: 100_000}
THR_SHOTS_DEFAULT, THR_CHUNK = 200_000, 20_000
BIT_D = [3, 5, 7, 9]
BIT_P = [0.025, 0.030, 0.035]
BIT_SHOTS = {(3, 0.030): 120_000, (5, 0.030): 120_000, (7, 0.030): 120_000, (7, 0.025): 120_000}
BIT_SHOTS_DEFAULT, BIT_CHUNK = 40_000, 4_000
UNIFORM_CELL = (7, 0.030)


def threshold_task(args):
    d, p, shots, seed = args
    HX, HZ, lz, lx = C.planar_code(d)
    mc, n = HZ.shape
    H, F = C.spacetime(HZ, lz, d)
    w = np.log((1 - p) / p)
    M = C.matching_fixed(H, F, w, w, d, n, mc)
    rng = np.random.default_rng(seed)
    _, _, _, det, truth = C.sample(rng, HZ, lz, d, p, C.sigma_for_flip(p), shots)
    return d, p, shots, int(np.sum(M.decode_batch(det)[:, 0] != truth))


def bits_task(args):
    d, p, shots, seed, tables, uniform = args
    HX, HZ, lz, lx = C.planar_code(d)
    mc, n = HZ.shape
    T = d
    H, F = C.spacetime(HZ, lz, T)
    sigma = C.sigma_for_flip(p)
    wdata = np.log((1 - p) / p)
    rng = np.random.default_rng(seed)
    _, y, _, det, truth = C.sample(rng, HZ, lz, T, p, sigma, shots)
    ub = C.UNIFORM_BITS if uniform else []
    fails = np.zeros((shots, len(C.MODES) + len(ub)), bool)
    hard = C.matching_fixed(H, F, wdata, tables[0][1][0], T, n, mc).decode_batch(det)[:, 0]
    fails[:, 0] = hard != truth
    for j, mode in enumerate(C.MODES[1:], start=1):
        L = C.signed_llr(y, sigma, mode, tables.get(mode))
        pred = C.matching_per_shot(H, F, wdata, np.abs(L).reshape(shots, -1), det)
        fails[:, j] = pred != truth
    for j, b in enumerate(ub, start=len(C.MODES)):
        pred = C.matching_per_shot(H, F, wdata, np.abs(C.uniform_llr(y, sigma, b)).reshape(shots, -1), det)
        fails[:, j] = pred != truth
    return d, p, C.tally(fails), C.pattern_counts(fails)


def fit_crossing(p, k1, n1, k2, n2, rng, boots=2000):
    """Crossing of two P_L(p) curves, each a weighted quadratic fit, with a bootstrap error."""
    grid = np.linspace(p[0], p[-1], 4001)

    def cross(r1, r2):
        def fit(r, n):
            w = 1 / np.sqrt(np.maximum(r * (1 - r), 1e-6) / n)
            return np.polyfit(p, r, 2, w=w)
        g = np.polyval(fit(r1, n1), grid) - np.polyval(fit(r2, n2), grid)
        s = np.nonzero(np.diff(np.sign(g)))[0]
        if len(s) == 0:
            return np.nan
        i = s[0]
        return grid[i] - g[i] * (grid[i + 1] - grid[i]) / (g[i + 1] - g[i])

    r1, r2 = k1 / n1, k2 / n2
    est = cross(r1, r2)
    bs = [cross(rng.binomial(n1, r1) / n1, rng.binomial(n2, r2) / n2) for _ in range(boots)]
    bs = np.array(bs)
    return float(est), float(np.nanstd(bs)), float(np.mean(np.isnan(bs)))


def main():
    t0 = time.time()
    tables = {}
    for p in BIT_P:
        s = C.sigma_for_flip(p)
        tables[p] = {b: C.quantizer(s, b)[:2] for b in [0, 1, 2, 3]}
    header = {}
    s03 = C.sigma_for_flip(0.03)
    for b in [0, 1, 2, 3]:
        thr, wl, mi = C.quantizer(s03, b)
        header[str(b)] = {"thresholds": thr.tolist(), "llr": wl.tolist(), "mi": mi}
    header["cont"] = {"mi": C.continuous_mi(s03)}

    thr_tasks = [(d, p, THR_CHUNK, [SEED, 1, d, int(round(p * 1e4)), c])
                 for d in THR_D for p in THR_P for c in range(THR_SHOTS.get(d, THR_SHOTS_DEFAULT) // THR_CHUNK)]
    bit_tasks = []
    for d in BIT_D:
        for p in BIT_P:
            shots = BIT_SHOTS.get((d, p), BIT_SHOTS_DEFAULT)
            uni = (d, p) == UNIFORM_CELL
            for c in range(shots // BIT_CHUNK):
                bit_tasks.append((d, p, BIT_CHUNK, [SEED, 2, d, int(round(p * 1e4)), c], tables[p], uni))
    bit_tasks.sort(key=lambda a: -(a[0] ** 2 * (4 + (len(C.UNIFORM_BITS) if a[5] else 0))))
    with Pool(C.WORKERS) as pool:
        bit_res = pool.map_async(bits_task, bit_tasks, chunksize=1)
        thr_res = pool.map(threshold_task, thr_tasks, chunksize=1)
        bit_res = bit_res.get()

    thr = {}
    for d, p, n, k in thr_res:
        a = thr.setdefault((d, p), [0, 0])
        a[0] += n
        a[1] += k
    threshold = {"d": THR_D, "p": THR_P,
                 "n": [[thr[(d, p)][0] for p in THR_P] for d in THR_D],
                 "k": [[thr[(d, p)][1] for p in THR_P] for d in THR_D]}
    rng = np.random.default_rng(SEED)
    crossings = []
    pp = np.array(THR_P)
    for i in range(len(THR_D) - 1):
        n1, k1 = np.array(threshold["n"][i]), np.array(threshold["k"][i])
        n2, k2 = np.array(threshold["n"][i + 1]), np.array(threshold["k"][i + 1])
        est, se, nan_frac = fit_crossing(pp, k1, n1, k2, n2, rng)
        crossings.append({"d1": THR_D[i], "d2": THR_D[i + 1], "p": est, "se": se, "no_cross_frac": nan_frac})
    threshold["crossings"] = crossings

    groups, pats = {}, {}
    for d, p, t, pat in bit_res:
        groups.setdefault((d, p), []).append(t)
        pats[(d, p)] = pats.get((d, p), 0) + pat
    bits = []
    for d in BIT_D:
        for p in BIT_P:
            t = C.merge(groups[(d, p)])
            bits.append({"d": d, "p": p, "tally": C.tally_to_json(t),
                         "uniform_bits": C.UNIFORM_BITS if (d, p) == UNIFORM_CELL else [],
                         "patterns": pats[(d, p)].tolist()})

    C.save_json("surface.json", {"quantizer_p0.03": header, "threshold": threshold, "bits": bits,
                                 "modes": C.MODE_NAMES, "seconds": time.time() - t0})
    print(f"surface: hard threshold crossings " + ", ".join(
        f"d{c['d1']}/d{c['d2']} {c['p']:.4f}+-{c['se']:.4f}" for c in crossings))
    for row in bits:
        t = C.tally_from_json(row["tally"])
        print(f"surface: d={row['d']} p={row['p']:.3f} n={t['n']} " +
              " ".join(f"{nm} {C.rate(t, j)[0]:.4f}" for j, nm in enumerate(C.MODE_NAMES)))
        if row["uniform_bits"]:
            print(f"surface: d={row['d']} p={row['p']:.3f} uniform truncation " + " ".join(
                f"{b}:{C.rate(t, len(C.MODES) + j)[0]:.4f}" for j, b in enumerate(row["uniform_bits"])))
    print(f"surface: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
