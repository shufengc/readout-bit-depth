"""Compare the prototype's uniform truncation grid with the grid of the paper's released code.

ur{b}: common.uniform_q, step 2^-b on q in [0, 1/2], zero held at 2^-(b+2).
pg{b}: released code of arXiv 2411.16228 (C++ quantizeMatrixVectorized at commit fba86b4 and
       softinfo.decode.truncate at HEAD): 2^b levels k * 0.5 / (2^b - 1), round to nearest;
       zero replaced by DBL_EPSILON in the original decoder, clipped to 1e-12 in the Python rewrite.
For each grid and b: number of levels, |y| thresholds, mutual information of the binning, the
assigned weight log((1-q_b)/q_b) per bin next to the calibrated bin LLR, and the zero-bin mass.
Readout model and sigma follow the prototype: sigma = common.sigma_for_flip(p).
"""
import sys

import numpy as np

sys.path.insert(0, "/Users/shufengc/Desktop/ELEN6887/project/feasibility/readout-bit-depth")
import common as C  # noqa: E402

EPS = np.finfo(float).eps


def thr_from_q(qb, sigma):
    qb = np.asarray(qb, float)
    return np.sort((sigma ** 2 / 2) * np.log((1 - qb) / qb))


def ur_bins(b):
    """q boundaries and the level of each bin, ordered from largest q (smallest |y|) to zero."""
    step = 2.0 ** -b
    levels = np.arange(2 ** (b - 1), -1, -1) * step          # 0.5, ..., step, 0
    bounds = (np.arange(2 ** (b - 1) - 1, -1, -1) + 0.5) * step
    stored = np.where(levels == 0, step / 4, levels)
    return bounds, levels, stored


def pg_bins(b, zero):
    n = 2 ** b - 1
    delta = 0.5 / n
    levels = np.arange(n, -1, -1) * delta
    bounds = (np.arange(n - 1, -1, -1) + 0.5) * delta
    stored = np.where(levels == 0, zero, levels)
    return bounds, levels, stored


def describe(name, sigma, bounds, levels, stored):
    thr = thr_from_q(bounds, sigma)                         # ascending |y|; bin 0 is |y| < thr[0]
    pc, pf = C.bin_probs(sigma, thr)
    calib = np.log(pc / pf)
    assigned = np.log((1 - stored) / stored)
    mi = C.quantized_mi(sigma, thr)
    mass = pc + pf
    rows = [f"    bin {k}: q level {levels[k]:.5f} stored {stored[k]:.3e} weight {assigned[k]:7.3f} "
            f"calibrated {calib[k]:7.3f} mass {mass[k]:.4f}" for k in range(len(levels))]
    return mi, len(levels), mass[-1], assigned[-1], calib[-1], rows, thr


def main():
    out = []
    for p in [0.03]:
        sigma = C.sigma_for_flip(p)
        out.append(f"p = {p}, sigma = {sigma:.6f}, continuous MI = {C.continuous_mi(sigma):.6f}, "
                   f"hard MI = {C.quantized_mi(sigma, []):.6f}")
        for b in range(1, 9):
            mi_opt = C.quantizer(sigma, b)[2] if b <= 4 else float("nan")
            blocks = [("ur", ur_bins(b)), ("pg eps", pg_bins(b, EPS)), ("pg 1e-12", pg_bins(b, 1e-12))]
            out.append(f"b = {b}: mi{b} MI = {mi_opt:.6f}")
            for name, (bounds, levels, stored) in blocks:
                mi, nl, zmass, zw, zc, rows, thr = describe(name, sigma, bounds, levels, stored)
                out.append(f"  {name:8s}{b}: levels {nl:3d}, MI {mi:.6f}, zero-bin mass {zmass:.4f}, "
                           f"zero-bin weight {zw:.3f} vs calibrated {zc:.3f}")
                if b <= 3 and name != "pg 1e-12":
                    out.append("    |y| thresholds " + ", ".join(f"{t:.4f}" for t in thr))
                    out += rows
    text = "\n".join(out)
    print(text)


if __name__ == "__main__":
    main()
