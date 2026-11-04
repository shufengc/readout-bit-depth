"""Decode the same full-run shots with uc5 and ur5, check that mi2 failures reproduce bit for bit,
and print extra paired differences from the stored failure matrices."""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diag_surface as D  # noqa: E402

C = D.C


def load(mode, d):
    z = np.load(os.path.join(HERE, f"fails_{mode}_d{d}.npz"))
    shape = tuple(z["shape"])
    f = np.unpackbits(z["fails"], axis=0, count=shape[0]).astype(bool)
    return f, list(z["arms"])


def pd(fa, fb):
    x = fa.astype(float) - fb.astype(float)
    return float(x.mean()), float(x.std() / np.sqrt(len(x)))


def main():
    sigma = C.sigma_for_flip(D.P)
    arms = ["mi2", "uc5", "ur5"]
    desc, meta = D.build_tables(sigma, arms)
    print("check:", D.check_bins(sigma, desc, arms))
    print("uc5 llr", np.round(meta["uc5"]["llr"], 3).tolist(), "MI", round(meta["uc5"]["mi"], 5))
    tasks = [(d, D.P, D.CHUNK, [D.SEED, 2, d, c], arms, desc) for d in (7, 5) for c in range(120000 // D.CHUNK)]
    with Pool(D.WORKERS) as pool:
        res = pool.map(D.task, tasks, chunksize=1)
    res.sort(key=lambda r: (r[0], r[1][3]))
    out = {}
    for d in (7, 5):
        new = np.concatenate([r[2] for r in res if r[0] == d], axis=0)
        old, oarms = load("full", d)
        same = bool(np.array_equal(new[:, 0], old[:, oarms.index("mi2")]))
        f = {a: old[:, i] for i, a in enumerate(oarms)}
        f["uc5"], f["ur5"] = new[:, 1], new[:, 2]
        n = len(new)
        print(f"\nd={d} n={n} mi2 failures identical to full run: {same}")
        rows = {}
        for a in ("uc5", "ur5"):
            B = f[a].mean()
            dl, se = pd(f[a], f["cont"])
            S = f["cont"].mean()
            both = np.mean(f[a] & f["cont"])
            R = B / S
            rse = np.sqrt(max((B + R ** 2 * S - 2 * R * both) / S ** 2, 0) / n)
            rows[a] = {"p_l": float(B), "se": float(np.sqrt(B * (1 - B) / n)), "ratio_to_cont": float(R),
                       "ratio_se": float(rse), "diff_vs_cont": dl, "diff_se": se,
                       "levels": meta[a]["levels"], "mi": meta[a]["mi"]}
            print(f"{a} P_L {B:.5f}+-{np.sqrt(B * (1 - B) / n):.5f} ratio {R:.4f}+-{rse:.4f} "
                  f"vs cont {dl:+.5f}+-{se:.5f}")
        pairs = {}
        for a, b in [("ur5", "uc5"), ("uc5", "mi2"), ("ur5", "mi2"), ("us3", "mi3"), ("us2", "mi2"),
                     ("uc6", "mi3"), ("uc3", "mi2"), ("uc4", "mi3"), ("uc2", "mi1"), ("ur6", "mi2"),
                     ("ur6", "mi3"), ("uc6", "us3"), ("mi2", "cont")]:
            dv, se = pd(f[a], f[b])
            pairs[f"{a}-{b}"] = (dv, se)
            print(f"  {a}-{b}: {dv:+.5f} +- {se:.5f} ({dv / se:+.2f} se)")
        out[str(d)] = {"identical_mi2": same, "arms": rows, "pairs": pairs}
    with open(os.path.join(HERE, "result_extra_b5.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
