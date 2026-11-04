"""Surface code d = 7, p = 0.03: mi1..mi3, ur5 and pz5 on the same shots as paper_grid_decode.py.
Same seed and chunks as paper_grid_decode.py, so the shots are identical to that run.
pz{b}: 2^b levels k * 0.5 / (2^b - 1), zero held at Delta/4 = 0.125/(2^b - 1), the midpoint of the zero bin.

ur{b}: common.uniform_llr, step 2^-b, zero held at 2^-(b+2).
pg{b}: 2^b levels k * 0.5 / (2^b - 1) on q in [0, 1/2], rounded to nearest, zero replaced by
       DBL_EPSILON, weight log((1 - q_b)/q_b): quantizeMatrixVectorized and decodeConvertorAll of the
       original C++ code at commit fba86b4 of github.com/quantumjim/soft_information_decoding.
cont: 2y/sigma^2. hard: fixed graph with the hard bin weight.
Usage: python paper_grid_decode.py <shots> <chunk> <workers> <out.json>
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, "/Users/shufengc/Desktop/ELEN6887/project/feasibility/readout-bit-depth")
import common as C  # noqa: E402

SEED = 4112026
D, P = 7, 0.03
BITS = [1, 2, 3, 4, 6, 8]
EPS = np.finfo(float).eps
ARMS = ["hard", "cont", "mi1", "mi2", "mi3", "ur5", "pz5"]


def paper_llr(y, sigma, b):
    q = np.exp(-np.logaddexp(0, np.abs(2 * y / sigma ** 2)))
    n = 2 ** b - 1
    qb = np.round(q / 0.5 * n) / n * 0.5
    qb = np.where(qb == 0, 0.125 / n, qb)
    return np.sign(y) * np.log((1 - qb) / qb)


def task(args):
    shots, chunk = args
    HX, HZ, lz, lx = C.planar_code(D)
    mc, n = HZ.shape
    T = D
    H, F = C.spacetime(HZ, lz, T)
    sigma = C.sigma_for_flip(P)
    wdata = np.log((1 - P) / P)
    rng = np.random.default_rng([SEED, chunk])
    _, y, _, det, truth = C.sample(rng, HZ, lz, T, P, sigma, shots)
    fails = np.zeros((shots, len(ARMS)), bool)
    hard_w = C.quantizer(sigma, 0)[1][0]
    fails[:, 0] = C.matching_fixed(H, F, wdata, hard_w, T, n, mc).decode_batch(det)[:, 0] != truth
    for j, arm in enumerate(ARMS[1:], start=1):
        if arm == "cont":
            L = 2 * y / sigma ** 2
        elif arm.startswith("mi"):
            L = C.signed_llr(y, sigma, int(arm[2:]), C.quantizer(sigma, int(arm[2:]))[:2])
        elif arm.startswith("ur"):
            L = C.uniform_llr(y, sigma, int(arm[2:]))
        else:
            L = paper_llr(y, sigma, int(arm[2:]))
        pred = C.matching_per_shot(H, F, wdata, np.abs(L).reshape(shots, -1), det)
        fails[:, j] = pred != truth
    return fails


def main():
    total, chunk, workers, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    t0 = time.time()
    tasks = [(chunk, c) for c in range(total // chunk)]
    with Pool(workers) as pool:
        res = pool.map(task, tasks, chunksize=1)
    fails = np.concatenate(res)
    N = len(fails)
    k = fails.sum(0)
    cont = fails[:, ARMS.index("cont")]
    rows = {}
    for j, arm in enumerate(ARMS):
        r = k[j] / N
        se = np.sqrt(r * (1 - r) / N)
        dif = fails[:, j].astype(float) - cont
        rows[arm] = {"k": int(k[j]), "rate": r, "se": se, "ratio_to_cont": r / (k[ARMS.index('cont')] / N),
                     "paired_diff": float(dif.mean()), "paired_diff_se": float(dif.std(ddof=1) / np.sqrt(N))}
    json.dump({"seed": SEED, "d": D, "p": P, "shots": N, "arms": rows, "seconds": time.time() - t0},
              open(out, "w"), indent=1)
    print(f"d={D} p={P} shots={N} seed={SEED} seconds={time.time() - t0:.0f}")
    for arm in ARMS:
        x = rows[arm]
        print(f"{arm:5s} P_L {x['rate']:.4f} +- {x['se']:.4f}  ratio to cont {x['ratio_to_cont']:.3f}  "
              f"paired diff {x['paired_diff']:+.4f} +- {x['paired_diff_se']:.4f}")


if __name__ == "__main__":
    main()
