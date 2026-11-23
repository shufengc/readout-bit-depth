"""Classical counterpart of member A's paired decomposition.

Same arm names, same contrasts, same paired statistics as A's
experiments/calibrated_readout.py, but on the HW4 (600,300) LDPC code with
sum-product BP over BPSK/AWGN. Every arm decodes the same noise draws.

    python experiments/ldpc_paired_decomposition.py [--ebn0 2.5] [--bits 2] [--frames 60000]

--bits counts RELIABILITY bits as in A's code (stored bits = bits + 1).
Writes results/2026-11-23-ldpc-classical/paired_decomposition_b{bits}_{ebn0}dB.json and .txt
"""
import argparse
import json
import time
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "feasibility", "readout-bit-depth"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
H_HW4 = os.path.join(ROOT, "feasibility", "readout-bit-depth", "parity-check.csv")
RESULTS = os.path.join(ROOT, "results", "2026-11-23-ldpc-classical")


import numpy as np

import readout_quantization as RQ
from classical_ldpc import channel as ch
from classical_ldpc import codes as lc
from classical_ldpc.decoders import LDPCDecoder

CONTRASTS = [  # (key, left, right) exactly as in A's JSON
    ("legacy_calibration", "ur{b}", "uc{b}"),
    ("released_grid_calibration", "pz{b}", "pc{b}"),
    ("domain_and_scale", "pc{b}", "us{b}"),
    ("level_placement", "us{b}", "mi{b}"),
    ("residual", "mi{b}", "cont"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", default=H_HW4)
    ap.add_argument("--ebn0", type=float, default=2.5)
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--frames", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--decoder", default="spa")
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--out", default=RESULTS)
    a = ap.parse_args()

    b = a.bits
    arms = ["hard", "cont", f"ur{b}", f"uc{b}", f"pg{b}", f"pz{b}", f"pc{b}", f"us{b}", f"mi{b}"]
    H = lc.load_H(a.H)
    dec = LDPCDecoder(H)
    sigma = ch.sigma_from_ebn0(a.ebn0, 0.5)
    ro = {k: RQ.build_readout(float(sigma), k) for k in arms}
    rng = np.random.default_rng(a.seed)
    fails = {k: [] for k in arms}
    t0 = time.time()
    for _ in range(a.frames // a.batch):
        y = 1.0 + sigma * rng.standard_normal((a.batch, dec.n))
        for k in arms:
            bits, _, _ = dec.decode(ro[k].signed_llr(y), algo=a.decoder)
            fails[k].append(bits.any(axis=1))
    F = {k: np.concatenate(v) for k, v in fails.items()}
    n = len(F["hard"])

    def contrast(l, r):
        lo = int((F[l] & ~F[r]).sum())
        ro_ = int((~F[l] & F[r]).sum())
        d = (lo - ro_) / n
        # paired (McNemar) standard error of the difference in failure rates
        se = np.sqrt(((lo + ro_) / n - d ** 2) / n)
        return dict(left=l, right=r, difference=d, standard_error=se,
                    left_only_fails=lo, right_only_fails=ro_,
                    normal_95=[d - 1.96 * se, d + 1.96 * se])

    out = dict(code="LDPC (600,300) HW4", decoder=a.decoder, ebn0_db=a.ebn0, sigma=sigma,
               reliability_bits=b, stored_bits=b + 1, frames=n, seed=a.seed,
               seconds=time.time() - t0,
               arms={k: dict(failures=int(F[k].sum()), block_error_rate=float(F[k].mean()),
                             mi=ro[k].mi, levels=ro[k].levels, stored_bits=ro[k].stored_bits)
                     for k in arms},
               contrasts={key: contrast(l.format(b=b), r.format(b=b)) for key, l, r in CONTRASTS})
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, f"paired_decomposition_b{b}_{a.ebn0:g}dB")
    with open(stem + ".json", "w") as f:
        json.dump(out, f, indent=2)
    lines = [f"LDPC (600,300) HW4, {a.decoder}, Eb/N0 = {a.ebn0} dB, {b}+1 stored bits, {n} paired frames", "",
             f"{'arm':6s} {'failures':>9s} {'BLER':>9s} {'levels':>6s} {'MI':>8s}"]
    for k in arms:
        r = out["arms"][k]
        lines.append(f"{k:6s} {r['failures']:9d} {r['block_error_rate']:9.5f} {str(r['levels']):>6s} {r['mi']:8.5f}")
    lines += ["", f"{'contrast':28s} {'left-right (pp)':>16s} {'95% interval (pp)':>22s}"]
    for key, c in out["contrasts"].items():
        lines.append(f"{key:28s} {100 * c['difference']:+16.3f}   [{100 * c['normal_95'][0]:+.3f}, {100 * c['normal_95'][1]:+.3f}]"
                     f"   ({c['left']} vs {c['right']})")
    txt = "\n".join(lines)
    with open(stem + ".txt", "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
