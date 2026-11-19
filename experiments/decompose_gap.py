"""Split saved repetition-memory counts into quantization loss and decoder loss.

repetition.py writes the paired failure tallies to out/repetition.json. report.py folds the
rates into results.json and drops the discordant matrix, so the differences below are read from
the tallies. Column order is ML modes, matching modes, then at d = 7 the uniform-truncation ML
and matching columns.

  python experiments/decompose_gap.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "feasibility", "readout-bit-depth"))
import common as C

OUT = os.path.join(ROOT, "results", "decoder-gap-saved", "summary.txt")
SOURCES = [
    ("baseline", "no flip layer before the perfect final round",
     os.path.join(ROOT, "results", "2026-11-12-baseline-repro", "out", "repetition.json")),
    ("final-flip", "one flip layer before the perfect final round",
     os.path.join(ROOT, "results", "2026-11-12-final-flip", "out", "repetition.json")),
]
# Printed Matching/ML ratios in the feasibility README, from the baseline at d = 7.
EXPECT = {("baseline", 7, "hard"): 1.197, ("baseline", 7, "1 bit"): 1.018}


def ratio(t, i, j):
    """Paired ratio P_i / P_j and its delta-method standard error."""
    n = t["n"]
    a, b = t["k"][i] / n, t["k"][j] / n
    if b == 0:
        return float("nan"), float("nan")
    r = a / b
    cov = C.second_moment(t, i, j) - a * b
    var = (a * (1 - a) + r ** 2 * b * (1 - b) - 2 * r * cov) / (n * b ** 2)
    return float(r), float(np.sqrt(max(var, 0.0)))


def pm(x, se, digits=6):
    return f"{x:.{digits}f}+-{se:.{digits}f}"


def arm_row(t, j, mw, cont):
    p_ml, se_ml = C.rate(t, j)
    p_mw, se_mw = C.rate(t, mw)
    q_diff, q_se = C.diff(t, j, cont)
    a_diff, a_se = C.diff(t, mw, j)
    a_ratio, a_rse = ratio(t, mw, j)
    return {"p_ml": p_ml, "se_ml": se_ml, "p_mw": p_mw, "se_mw": se_mw,
            "quant_diff": q_diff, "quant_se": q_se, "algo_diff": a_diff, "algo_se": a_se,
            "algo_ratio": a_ratio, "algo_ratio_se": a_rse}


def main():
    lines = []
    w = lines.append
    w("Quantization loss and decoder loss on the saved repetition-memory counts")
    w("Quantization loss is P_ML(b) - P_ML(cont). Decoder loss is P_MWPM(b) - P_ML(b).")
    w("Both use the paired difference. The ratio is P_MWPM(b) / P_ML(b).")
    w("Uniform truncation is listed apart: the trellis treats the truncated q as the true channel,")
    w("so a lower matching error there is not a failure of maximum likelihood.")
    w("")
    checks = []
    for name, convention, path in SOURCES:
        with open(path) as fh:
            data = json.load(fh)
        modes = data["modes"]
        nm = len(modes)
        cont = modes.index("cont")
        w(f"Source {name}: {convention}")
        w(f"  p = {data['p']}, sigma = {data['sigma']}, file {os.path.relpath(path, ROOT)}")
        w("  arm      P_ML                 P_MWPM               ML(b)-ML(cont)       MWPM-ML              MWPM/ML")
        for row in data["bits"]:
            t = C.tally_from_json(row["tally"])
            w(f"  d = {row['d']}, shots = {t['n']}")
            for j, mode in enumerate(modes):
                r = arm_row(t, j, nm + j, cont)
                w(f"  {mode:8s} {pm(r['p_ml'], r['se_ml'])}  {pm(r['p_mw'], r['se_mw'])}  "
                  f"{pm(r['quant_diff'], r['quant_se'])}  {pm(r['algo_diff'], r['algo_se'])}  "
                  f"{r['algo_ratio']:.4f}+-{r['algo_ratio_se']:.4f}")
                key = (name, row["d"], mode)
                if key in EXPECT:
                    got, exp = r["algo_ratio"], EXPECT[key]
                    ok = abs(got - exp) < 0.001
                    checks.append((key, got, exp, ok))
            hard = arm_row(t, modes.index("hard"), nm + modes.index("hard"), cont)
            excess = hard["quant_diff"] + hard["algo_diff"]
            share = hard["quant_diff"] / excess if excess else float("nan")
            w(f"  hard excess over continuous ML: quantization {hard['quant_diff']:.6f}, "
              f"decoder {hard['algo_diff']:.6f}, quantization share of the sum {share:.3f}")
            bits = row["uniform_bits"]
            if bits:
                w("  uniform truncation, same shots, d = 7")
                w("  bits  P_ML                 P_MWPM               MWPM-ML              note")
                nu = len(bits)
                for j, b in enumerate(bits):
                    r = arm_row(t, 2 * nm + j, 2 * nm + nu + j, cont)
                    note = "matching lower" if r["algo_diff"] < 0 else ""
                    w(f"  {b:4d}  {pm(r['p_ml'], r['se_ml'])}  {pm(r['p_mw'], r['se_mw'])}  "
                      f"{pm(r['algo_diff'], r['algo_se'])}  {note}")
            w("")
    w("Checks against the printed baseline ratios at d = 7")
    for key, got, exp, ok in checks:
        w(f"  {key[0]} d={key[1]} {key[2]}: {got:.4f} against {exp:.3f}  {'OK' if ok else 'FAIL'}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {os.path.relpath(OUT, ROOT)}")
    if not checks or not all(ok for *_, ok in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
