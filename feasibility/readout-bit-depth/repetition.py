"""Repetition-code memory with quantized analog readout: exact ML against matching on the same shots.

Part 1, readout bit sweep: d = 5, 7, 9, T = d noisy rounds plus a perfect final round, p = 0.06,
sigma = 0.6. Each shot is decoded by the exact trellis ML decoder and by per-shot weighted
matching, with hard, 1-bit, 2-bit, 3-bit and continuous readout. At d = 7 the same shots are also
decoded by ML and matching with the uniform truncation baseline of arXiv 2411.16228,
1 to 8 bits. Column order: ML modes, matching modes, ML uniform, matching uniform.
Part 2, 1-bit threshold sweep at d = 7: logical error against the threshold t on |y|, compared
with the MI-optimal threshold. ML on 1e6 paired shots. On the first 1e5 of them ML and matching
are tallied together, so the ML against matching comparison is paired as well.
Writes out/repetition.json.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

SEED = 20261103
P, SIGMA = 0.06, 0.6
BIT_D = [5, 7, 9]
BIT_SHOTS = {5: 200_000, 7: 400_000, 9: 200_000}
CHUNK = 20_000
UNIFORM_D = 7
SWEEP_D = 7
SWEEP_T = [0.15, 0.25, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.90]
SWEEP_SHOTS, SWEEP_MWPM_SHOTS = 1_000_000, 100_000


def setup(d):
    HZ, lz = C.repetition_memory_code(d)
    H, F = C.spacetime(HZ, lz, d)
    return HZ, lz, H, F


def bits_task(args):
    d, shots, seed, tables = args
    HZ, lz, H, F = setup(d)
    T = d
    wdata = np.log((1 - P) / P)
    rng = np.random.default_rng(seed)
    _, y, final, det, truth = C.sample(rng, HZ, lz, T, P, SIGMA, shots)
    nm = len(C.MODES)
    ub = C.UNIFORM_BITS if d == UNIFORM_D else []
    nu = len(ub)
    fails = np.zeros((shots, 2 * nm + 2 * nu), bool)
    for j, mode in enumerate(C.MODES):
        L = C.signed_llr(y, SIGMA, mode, tables.get(mode))
        fails[:, j] = (C.trellis_ml(d, P, L, final) > 0) != truth
        if mode == 0:
            pred = C.matching_fixed(H, F, wdata, tables[0][1][0], T, d, d - 1).decode_batch(det)[:, 0]
        else:
            pred = C.matching_per_shot(H, F, wdata, np.abs(L).reshape(shots, -1), det)
        fails[:, nm + j] = pred != truth
    for j, b in enumerate(ub):
        L = C.uniform_llr(y, SIGMA, b)
        fails[:, 2 * nm + j] = (C.trellis_ml(d, P, L, final) > 0) != truth
        fails[:, 2 * nm + nu + j] = C.matching_per_shot(H, F, wdata, np.abs(L).reshape(shots, -1), det) != truth
    return d, C.tally(fails)


def sweep_task(args):
    shots, seed, tlist, do_mwpm = args
    d = T = SWEEP_D
    HZ, lz, H, F = setup(d)
    wdata = np.log((1 - P) / P)
    rng = np.random.default_rng(seed)
    _, y, final, det, truth = C.sample(rng, HZ, lz, T, P, SIGMA, shots)
    ml = np.zeros((shots, len(tlist)), bool)
    mw = np.zeros((shots, len(tlist)), bool) if do_mwpm else None
    for j, t in enumerate(tlist):
        L = C.signed_llr(y, SIGMA, 1, (np.array([t]), C.bin_llr(SIGMA, [t])))
        ml[:, j] = (C.trellis_ml(d, P, L, final) > 0) != truth
        if do_mwpm:
            mw[:, j] = C.matching_per_shot(H, F, wdata, np.abs(L).reshape(shots, -1), det) != truth
    return C.tally(ml), (C.tally(np.hstack([ml, mw])) if do_mwpm else None)


def main():
    t0 = time.time()
    tables = {b: C.quantizer(SIGMA, b)[:2] for b in [0, 1, 2, 3]}
    mi = [C.readout_mi(SIGMA, m) for m in C.MODES]
    t_mi = float(tables[1][0][0])
    tlist = sorted(SWEEP_T + [round(t_mi, 4)])

    bit_tasks = [(d, CHUNK, [SEED, 1, d, c], tables) for d in BIT_D for c in range(BIT_SHOTS[d] // CHUNK)]
    bit_tasks.sort(key=lambda a: -a[0])
    n_mw = SWEEP_MWPM_SHOTS // CHUNK
    sweep_tasks = [(CHUNK, [SEED, 2, c], tlist, c < n_mw) for c in range(SWEEP_SHOTS // CHUNK)]
    sweep_tasks.sort(key=lambda a: not a[3])
    with Pool(C.WORKERS) as pool:
        r_bits = pool.map_async(bits_task, bit_tasks, chunksize=1)
        r_sweep = pool.map(sweep_task, sweep_tasks, chunksize=1)
        r_bits = r_bits.get()

    groups = {}
    for d, t in r_bits:
        groups.setdefault(d, []).append(t)
    bits = [{"d": d, "tally": C.tally_to_json(C.merge(groups[d])),
             "uniform_bits": C.UNIFORM_BITS if d == UNIFORM_D else []} for d in BIT_D]
    ml_t = C.merge([a for a, _ in r_sweep])
    mw_t = C.merge([b for _, b in r_sweep if b is not None])
    sweep = {"d": SWEEP_D, "t": tlist, "t_mi": t_mi,
             "mi": [C.quantized_mi(SIGMA, [t]) for t in tlist],
             "llr": [C.bin_llr(SIGMA, [t]).tolist() for t in tlist],
             "ml": C.tally_to_json(ml_t), "mwpm": C.tally_to_json(mw_t)}
    C.save_json("repetition.json", {
        "p": P, "sigma": SIGMA, "q_hard": float(np.exp(-np.logaddexp(0, tables[0][1][0]))),
        "modes": C.MODE_NAMES, "mi": mi,
        "tables": {str(b): {"thresholds": tables[b][0].tolist(), "llr": tables[b][1].tolist()} for b in tables},
        "bits": bits, "sweep": sweep, "seconds": time.time() - t0})

    for row in bits:
        t = C.tally_from_json(row["tally"])
        nm = len(C.MODES)
        print(f"repetition: d={row['d']} n={t['n']} " + " ".join(
            f"{name} ML {C.rate(t, j)[0]:.4f} MWPM {C.rate(t, nm + j)[0]:.4f};" for j, name in enumerate(C.MODE_NAMES)))
        nu = len(row["uniform_bits"])
        if nu:
            print(f"repetition: d={row['d']} uniform truncation " + " ".join(
                f"{b}: ML {C.rate(t, 2 * nm + j)[0]:.4f} MWPM {C.rate(t, 2 * nm + nu + j)[0]:.4f};"
                for j, b in enumerate(row["uniform_bits"])))
    print(f"repetition: 1-bit sweep, MI-optimal t={t_mi:.4f}, ML n={ml_t['n']}: " + " ".join(
        f"{t:.3f}:{C.rate(ml_t, j)[0]:.5f}" for j, t in enumerate(tlist)))
    print(f"repetition: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
