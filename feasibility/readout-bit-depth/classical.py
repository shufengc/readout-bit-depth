"""Classical counterpart: the hw4 (600,300) LDPC code over BI-AWGN with the same b-bit quantizer.

Part 1: R = 1/2 Shannon limit of the quantized channel for every b, from the quantized mutual
information, plus independent closed forms for the BSC and BI-AWGN limits.
Part 2: BP-100 block error rate for every b on an Eb/N0 grid. All modes at one Eb/N0 decode the
same noise samples. The Eb/N0 needed for BLER 1e-2 comes from log-linear interpolation. The share
of the hard-to-continuous dB gain gets its standard error from a joint bootstrap that resamples the
per-frame failure patterns, so modes decoded on the same noise keep their correlation.
Part 3: BP-16 with continuous LLRs at the hw4 SNR points 5.0 and 5.5 dB, against hw4 results.csv.
Writes out/classical.json.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq
from scipy.stats import norm
from ldpc import BpDecoder

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

SEED = 20261104
R = 0.5
GRID = {0: [2.25, 3.5, 3.75, 4.0, 4.25, 4.5],
        1: [2.25, 2.5, 2.75, 3.0, 3.25],
        2: [2.0, 2.25, 2.5, 2.75],
        3: [2.0, 2.25, 2.5, 2.75],
        "cont": [1.75, 2.0, 2.25, 2.5]}
FRAMES, CHUNK = 20_000, 2_000
TARGET = 1e-2
HW4_POINTS = [(5.0, 363, 50), (5.5, 2366, 50)]          # SNR = 2/sigma^2 in dB, blocks, errors
# SNR = 2/sigma^2 and Eb/N0 = 1/(2 R sigma^2), so Eb/N0 = SNR/(4R), 3.01 dB below SNR at R = 1/2.
HW4_FRAMES = {5.0: 4_000, 5.5: 20_000}


def load_hw4():
    rows = np.loadtxt(os.path.join(C.HERE, "parity-check.csv"), delimiter=",", dtype=int)
    m = rows.shape[0]
    return sp.csr_matrix((np.ones(rows.size, np.uint8), (np.repeat(np.arange(m), rows.shape[1]), rows.ravel())),
                         shape=(m, 600))


def sigma_of(ebn0_db, rate=R):
    return np.sqrt(1 / (2 * rate * 10 ** (ebn0_db / 10)))


def bler_task(args):
    eb, frames, seed, modes, tables, max_iter = args
    H = load_hw4()
    s = sigma_of(eb)
    dec = BpDecoder(H, error_rate=0.05, max_iter=max_iter, bp_method="product_sum")
    rng = np.random.default_rng(seed)
    fails = np.zeros((frames, len(modes)), bool)
    for f in range(frames):
        y = 1 + s * rng.standard_normal(600)          # all-zero codeword, BPSK 0 -> +1
        for j, mode in enumerate(modes):
            L = C.signed_llr(y, s, mode, tables.get(mode))
            hard = (L < 0).astype(np.uint8)
            dec.update_channel_probs(1 / (1 + np.exp(np.abs(L))))
            e = dec.decode((H @ hard) % 2)
            fails[f, j] = bool((hard ^ e).any())
    return eb, max_iter, modes, C.tally(fails), C.pattern_counts(fails)


def interp_target(ebs, k, n, rng, boots=2000):
    """Eb/N0 where log10 BLER crosses TARGET, linear between bracketing grid points."""
    ebs = np.asarray(ebs, float)

    def cross(r):
        lr = np.log10(np.maximum(r, 0.5 / n))
        below = np.nonzero(r <= TARGET)[0]
        if len(below) == 0 or below[0] == 0:
            return np.nan
        i = below[0]
        return ebs[i - 1] + (np.log10(TARGET) - lr[i - 1]) * (ebs[i] - ebs[i - 1]) / (lr[i] - lr[i - 1])

    r = k / n
    est = cross(r)
    bs = np.array([cross(rng.binomial(n, r) / n) for _ in range(boots)])
    return float(est), float(np.nanstd(bs))


def cross_target(ebs, k, n):
    """Point crossing of log10 BLER through TARGET for one set of counts, as in interp_target."""
    ebs, r = np.asarray(ebs, float), np.asarray(k) / np.asarray(n)
    lr = np.log10(np.maximum(r, 0.5 / np.asarray(n)))
    below = np.nonzero(r <= TARGET)[0]
    if len(below) == 0 or below[0] == 0:
        return np.nan
    i = below[0]
    return ebs[i - 1] + (np.log10(TARGET) - lr[i - 1]) * (ebs[i] - ebs[i - 1]) / (lr[i] - lr[i - 1])


def joint_shares(bler, pats, required, rng, boots=2000):
    """Share (E_hard - E_b)/(E_hard - E_cont) of the dB gain at BLER 1e-2. Standard errors from a
    joint bootstrap: at each Eb/N0 the per-frame failure patterns of all modes are resampled together,
    and different Eb/N0 points are independent. Also returns the standard error that treats the
    per-mode bootstrap errors as independent, the earlier conservative formula."""
    names = C.MODE_NAMES
    draws = {eb: C.resample_k(pat, rng, boots) for eb, (modes, pat) in pats.items()}
    E = np.full((boots, len(names)), np.nan)
    for m, name in enumerate(names):
        ebs = bler[name]["ebn0"]
        n = np.array(bler[name]["n"])
        for bi in range(boots):
            k = [draws[eb][bi, pats[eb][0].index(name)] for eb in ebs]
            E[bi, m] = cross_target(ebs, np.array(k), n)
    eh, es = required["hard"][0], required["cont"][0]
    out = {}
    for m, name in enumerate(names):
        f = (eh - required[name][0]) / (eh - es)
        if name in ("hard", "cont"):
            out[name] = {"f": float(f), "se": 0.0, "se_independent": 0.0}
            continue
        fb = (E[:, 0] - E[:, m]) / (E[:, 0] - E[:, -1])
        sh, sb, ss = required["hard"][1], required[name][1], required["cont"][1]
        se_ind = np.sqrt((1 - f) ** 2 * sh ** 2 + sb ** 2 + f ** 2 * ss ** 2) / (eh - es)
        out[name] = {"f": float(f), "se": float(np.nanstd(fb)), "se_independent": float(se_ind)}
    return out


def main():
    t0 = time.time()
    # Part 1: Shannon limits of the quantized channel
    limits = {}
    for mode, name in zip(C.MODES, C.MODE_NAMES):
        limits[name] = brentq(lambda db: C.readout_mi(sigma_of(db), mode) - R, -1.0, 4.0, xtol=1e-5)
    h2 = lambda x: -x * np.log2(x) - (1 - x) * np.log2(1 - x)
    bsc = brentq(lambda db: 1 - h2(norm.sf(1 / sigma_of(db))) - R, -1.0, 4.0, xtol=1e-6)
    biawgn = brentq(lambda db: C.continuous_mi(sigma_of(db)) - R, -1.0, 4.0, xtol=1e-6)

    # Part 2 and 3 tasks
    ebs = sorted({eb for g in GRID.values() for eb in g})
    tasks = []
    for eb in ebs:
        modes = [m for m in C.MODES if eb in GRID[m]]
        s = sigma_of(eb)
        tables = {m: C.quantizer(s, m)[:2] for m in modes if m != "cont"}
        for c in range(FRAMES // CHUNK):
            tasks.append((eb, CHUNK, [SEED, 1, int(eb * 100), c], modes, tables, 100))
    for snr, _, _ in HW4_POINTS:
        for c in range(HW4_FRAMES[snr] // CHUNK):
            tasks.append((snr - 10 * np.log10(4 * R), CHUNK, [SEED, 2, int(snr * 100), c], ["cont"], {}, 16))
    tasks.sort(key=lambda a: a[0])                    # low Eb/N0 first, the slow frames
    with Pool(C.WORKERS) as pool:
        res = pool.map(bler_task, tasks, chunksize=1)

    groups, gpats = {}, {}
    for eb, it, modes, t, pat in res:
        key = (round(eb, 6), it, tuple(modes))
        groups.setdefault(key, []).append(t)
        gpats[key] = gpats.get(key, 0) + pat
    bler = {name: {"ebn0": [], "n": [], "k": []} for name in C.MODE_NAMES}
    paired, pats = {}, {}
    for (eb, it, modes), ts in sorted(groups.items(), key=lambda kv: kv[0][0]):
        if it != 100:
            continue
        t = C.merge(ts)
        names = [C.MODE_NAMES[C.MODES.index(m)] for m in modes]
        pat = gpats[(eb, it, modes)]
        paired[str(eb)] = {"modes": names, "tally": C.tally_to_json(t), "patterns": pat.tolist()}
        pats[eb] = (names, pat)
        for j, m in enumerate(modes):
            name = C.MODE_NAMES[C.MODES.index(m)]
            bler[name]["ebn0"].append(eb)
            bler[name]["n"].append(int(t["n"]))
            bler[name]["k"].append(int(t["k"][j]))
    rng = np.random.default_rng(SEED)
    required = {}
    for name in C.MODE_NAMES:
        b = bler[name]
        required[name] = interp_target(b["ebn0"], np.array(b["k"]), np.array(b["n"]), rng)
    shares = joint_shares(bler, pats, required, np.random.default_rng([SEED, 9]))
    hw4 = []
    for snr, blocks, errs in HW4_POINTS:
        eb = round(snr - 10 * np.log10(4 * R), 6)
        t = C.merge(groups[(eb, 16, ("cont",))])
        hw4.append({"snr_db": snr, "ebn0_db": eb, "hw4_blocks": blocks, "hw4_errors": errs,
                    "n": t["n"], "k": int(t["k"][0])})

    C.save_json("classical.json", {
        "rate": R, "limits_db": limits, "bsc_limit_db": bsc, "biawgn_limit_db": biawgn,
        "bler": bler, "paired": paired, "required_db_at_1e-2": required, "share_db": shares, "hw4_bp16": hw4,
        "seconds": time.time() - t0})
    print("classical: R=1/2 limits " + ", ".join(f"{k} {v:.3f} dB" for k, v in limits.items()) +
          f"; BSC {bsc:.3f} dB, BI-AWGN {biawgn:.3f} dB")
    print("classical: Eb/N0 at BLER 1e-2 " + ", ".join(f"{k} {v[0]:.3f}+-{v[1]:.3f}" for k, v in required.items()))
    print("classical: dB share, joint SE (independent SE) " + ", ".join(
        f"{k} {v['f']:.3f}+-{v['se']:.3f} ({v['se_independent']:.3f})" for k, v in shares.items()))
    for h in hw4:
        print(f"classical: BP-16 at SNR {h['snr_db']} dB BLER {h['k'] / h['n']:.4f} ({h['k']}/{h['n']}), "
              f"hw4 {h['hw4_errors'] / h['hw4_blocks']:.4f}")
    print(f"classical: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
