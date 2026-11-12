"""Merge out/*.json into results.json, write results.txt and draw figure.png.
Usage: python report.py <start epoch seconds of run.sh>"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, VIOLET, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#0b0b0b", "#8a8984"
D_RAMP = ["#b7d3f2", "#86b3e8", "#5592db", "#2a6fc4", "#1b4a85"]


def rate_row(t, j):
    r, se = C.rate(t, j)
    return {"p_l": r, "se": se}


def ratio_row(t, i, j):
    """Paired ratio P_i / P_j with a delta-method standard error that keeps the covariance."""
    n = t["n"]
    a, b = t["k"][i] / n, t["k"][j] / n
    r = a / b
    cov = C.second_moment(t, i, j) - a * b
    var = (a * (1 - a) + r ** 2 * b * (1 - b) - 2 * r * cov) / (n * b ** 2)
    return {"ratio": float(r), "se": float(np.sqrt(max(var, 0.0)))}


def shares(t, ih, ib, isoft):
    lin = C.gap_fraction(t, ih, ib, isoft)
    lg = C.gap_fraction_log(t, ih, ib, isoft)
    return {"f": lin[0], "se": lin[1], "f_log": lg[0], "se_log": lg[1]}


def equivalent_p_shares(rows, d, rng, boots=2000):
    """Share of the hard-to-continuous shift in ln p at fixed P_L, the quantum analog of a dB share.
    Target P* = sqrt(P_hard(p1) P_hard(p2)) at the two lowest p on the grid, fixed at the point
    estimate. For each mode, p* is where ln P_L, piecewise linear in ln p between grid points, crosses
    ln P*, extrapolated from the nearest segment when outside. Standard errors from a joint bootstrap
    of the failure patterns in each cell; cells at different p are independent."""
    rs = sorted([r for r in rows if r["d"] == d], key=lambda r: r["p"])
    nm = len(C.MODES)
    lp = np.log([r["p"] for r in rs])
    n = np.array([r["tally"]["n"] for r in rs], float)
    k = np.array([r["tally"]["k"][:nm] for r in rs], float)
    target = 0.5 * (np.log(k[0, 0] / n[0]) + np.log(k[1, 0] / n[1]))

    def pstar(kk):
        lr = np.log(np.maximum(kk, 0.5) / n[:, None])
        out = np.empty(nm)
        for m in range(nm):
            y = lr[:, m]
            i = int(np.clip(np.searchsorted(y, target) - 1, 0, len(y) - 2))
            out[m] = lp[i] + (target - y[i]) * (lp[i + 1] - lp[i]) / (y[i + 1] - y[i])
        return out

    def share(ls):
        return (ls - ls[0]) / (ls[-1] - ls[0])

    est = pstar(k)
    draws = [C.resample_k(r["patterns"], rng, boots, cols=range(nm)) for r in rs]
    bs = np.array([share(pstar(np.array([dr[b] for dr in draws], float))) for b in range(boots)])
    inside = [bool(lp[0] <= v <= lp[-1]) for v in est]
    return {"d": d, "target_p_l": float(np.exp(target)), "p_star": np.exp(est).tolist(), "inside_grid": inside,
            "share": share(est).tolist(), "se": np.nanstd(bs, axis=0).tolist()}


def main():
    start = float(sys.argv[1]) if len(sys.argv) > 1 else None
    sf, rp, cl = C.load_json("surface.json"), C.load_json("repetition.json"), C.load_json("classical.json")
    checks = C.load_json("checks.json")
    nm = len(C.MODES)
    noise = ("phenomenological bit flips, T = d flip layers each followed by a noisy round, then one more flip layer "
             "and one perfect final round" if C.FINAL_FLIP else
             "phenomenological bit flips, T = d flip layers each followed by a noisy round, plus one perfect final round of the same data state")
    res = {"model": {"noise": noise,
                     "readout": "y = (1 - 2 s) + sigma N(0,1); surface code sigma = 1/Q^-1(p); repetition sigma = 0.6",
                     "quantizer": "b reliability bits plus sign, MI-optimal thresholds on |y|, bin LLR log P(bin|correct)/P(bin|flipped)",
                     "modes": C.MODE_NAMES, "workers": C.WORKERS}}

    # surface code
    th = sf["threshold"]
    res["surface_threshold"] = {
        "d": th["d"], "p": th["p"],
        "p_l": [[k / n for k, n in zip(kr, nr)] for kr, nr in zip(th["k"], th["n"])],
        "shots": th["n"], "crossings": th["crossings"]}
    srows = []
    for row in sf["bits"]:
        t = C.tally_from_json(row["tally"])
        r = {"d": row["d"], "p": row["p"], "shots": t["n"],
             "modes": {nmn: rate_row(t, j) for j, nmn in enumerate(C.MODE_NAMES)},
             "gap_fraction": {nmn: shares(t, 0, j, nm - 1) for j, nmn in enumerate(C.MODE_NAMES)},
             "paired_diff_vs_cont": {nmn: dict(zip(("diff", "se"), C.diff(t, j, nm - 1))) for j, nmn in enumerate(C.MODE_NAMES[:-1])},
             "ratio_vs_cont": {nmn: ratio_row(t, j, nm - 1) for j, nmn in enumerate(C.MODE_NAMES)}}
        if row["uniform_bits"]:
            r["uniform"] = [{"bits": b, **rate_row(t, nm + j), "ratio_vs_cont": ratio_row(t, nm + j, nm - 1),
                             "diff_vs_cont": dict(zip(("diff", "se"), C.diff(t, nm + j, nm - 1)))}
                            for j, b in enumerate(row["uniform_bits"])]
        srows.append(r)
    res["surface_bits"] = srows
    res["quantizer_p0.03"] = sf["quantizer_p0.03"]
    rng = np.random.default_rng(20261105)
    res["surface_equivalent_p"] = [equivalent_p_shares(sf["bits"], d, rng) for d in sorted({r["d"] for r in sf["bits"]})]

    # repetition memory
    rrows = []
    for row in rp["bits"]:
        t = C.tally_from_json(row["tally"])
        r = {"d": row["d"], "shots": t["n"], "modes": {}}
        for j, nmn in enumerate(C.MODE_NAMES):
            dd, dse = C.diff(t, nm + j, j)
            r["modes"][nmn] = {"mi": rp["mi"][j], "ml": rate_row(t, j), "mwpm": rate_row(t, nm + j),
                               "mwpm_minus_ml": {"diff": dd, "se": dse},
                               "ratio_mwpm_ml": C.rate(t, nm + j)[0] / C.rate(t, j)[0]}
        r["gap_fraction_ml"] = {nmn: shares(t, 0, j, nm - 1) for j, nmn in enumerate(C.MODE_NAMES)}
        r["gap_fraction_mwpm"] = {nmn: shares(t, nm, nm + j, 2 * nm - 1) for j, nmn in enumerate(C.MODE_NAMES)}
        r["ratio_ml_vs_cont"] = {nmn: ratio_row(t, j, nm - 1) for j, nmn in enumerate(C.MODE_NAMES)}
        nu = len(row["uniform_bits"])
        if nu:
            r["uniform"] = [{"bits": b, "ml": rate_row(t, 2 * nm + j), "mwpm": rate_row(t, 2 * nm + nu + j),
                             "ml_ratio_vs_cont": ratio_row(t, 2 * nm + j, nm - 1),
                             "ml_diff_vs_cont": dict(zip(("diff", "se"), C.diff(t, 2 * nm + j, nm - 1))),
                             "mwpm_ratio_vs_ml_cont": ratio_row(t, 2 * nm + nu + j, nm - 1)}
                            for j, b in enumerate(row["uniform_bits"])]
        rrows.append(r)
    res["repetition_bits"] = {"p": rp["p"], "sigma": rp["sigma"], "q_hard": rp["q_hard"], "rows": rrows,
                              "tables": rp["tables"]}
    sw = rp["sweep"]
    ml = C.tally_from_json(sw["ml"])
    both = C.tally_from_json(sw["mwpm"])
    tl = sw["t"]
    nt = len(tl)
    jmi = int(np.argmin(np.abs(np.array(tl) - sw["t_mi"])))
    jbest = int(np.argmin(ml["k"]))
    res["one_bit_sweep"] = {
        "d": sw["d"], "t_mi": sw["t_mi"], "shots_ml": ml["n"], "shots_mwpm": both["n"],
        "rows": [{"t": t, "mi": sw["mi"][j], "llr": sw["llr"][j], "ml": rate_row(ml, j),
                  "ml_minus_ml_at_t_mi": dict(zip(("diff", "se"), C.diff(ml, j, jmi))),
                  "mwpm": rate_row(both, nt + j), "ml_same_shots": rate_row(both, j)} for j, t in enumerate(tl)],
        "best_t": tl[jbest], "best_minus_t_mi": dict(zip(("diff", "se"), C.diff(ml, jbest, jmi)))}

    # classical
    req = {k: tuple(v) for k, v in cl["required_db_at_1e-2"].items()}
    lim = cl["limits_db"]
    res["classical"] = {
        "limits_db": lim, "bsc_limit_db": cl["bsc_limit_db"], "biawgn_limit_db": cl["biawgn_limit_db"],
        "required_db_at_1e-2": {k: {"ebn0": v[0], "se": v[1]} for k, v in req.items()},
        "fraction_limit": {k: (lim["hard"] - lim[k]) / (lim["hard"] - lim["cont"]) for k in C.MODE_NAMES},
        "fraction_bp": cl["share_db"],
        "bler": {k: {"ebn0": v["ebn0"], "bler": [a / b for a, b in zip(v["k"], v["n"])], "frames": v["n"], "errors": v["k"]}
                 for k, v in cl["bler"].items()},
        "hw4_bp16": cl["hw4_bp16"]}
    res["checks"] = checks
    secs = {"surface": sf["seconds"], "repetition": rp["seconds"], "classical": cl["seconds"]}
    if start is not None:
        secs["total"] = time.time() - start
    res["seconds"] = secs
    with open(os.path.join(C.RESULTS, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    write_text(res)
    draw(res)
    print(f"report: wrote results.json, results.txt, figure.png" +
          (f", total {secs['total']:.0f} s" if start else ""))


def write_text(res):
    L = []
    w = L.append
    w("Readout bit depth for syndrome decoding: feasibility results")
    w("")
    w("Model: " + res["model"]["noise"] + ". Readout: " + res["model"]["readout"] + ".")
    w("Quantizer: " + res["model"]["quantizer"] + ". Errors are one standard error; paired differences use the same shots.")
    w("Every P_L is per memory experiment: d + 1 flip layers, d informative noisy rounds, one perfect final round."
      if C.FINAL_FLIP else
      "Every P_L is per memory experiment: d flip layers, d - 1 informative noisy rounds, one perfect final round.")
    w("")
    w("1. Surface code, hard-readout threshold, matching")
    th = res["surface_threshold"]
    w("   d   shots   " + "  ".join(f"p={p:.3f}" for p in th["p"]))
    for i, d in enumerate(th["d"]):
        w(f"  {d:2d}  {th['shots'][i][0]:6d}   " + "  ".join(f"{v:7.4f}" for v in th["p_l"][i]))
    for c in th["crossings"]:
        w(f"   crossing d={c['d1']}/{c['d2']}: p = {c['p']:.4f} +- {c['se']:.4f}")
    w("   published phenomenological MWPM threshold: 0.0293")
    w("")
    w("2. Surface code, logical error against readout bits, every shot decoded in all five modes")
    w("   d   p      shots   " + "  ".join(f"{m:>15s}" for m in C.MODE_NAMES))
    for r in res["surface_bits"]:
        cells = "  ".join(f"{r['modes'][m]['p_l']:.4f}+-{r['modes'][m]['se']:.4f}" for m in C.MODE_NAMES)
        w(f"  {r['d']:2d}  {r['p']:.3f}  {r['shots']:6d}   {cells}")
    w("   share of the hard-to-continuous gain on paired shots, linear P_L and log P_L")
    w("   d   p        1 bit lin      1 bit log      2 bits lin     2 bits log     3 bits lin     3 bits log")
    for r in res["surface_bits"]:
        g = r["gap_fraction"]
        w(f"  {r['d']:2d}  {r['p']:.3f}  " + "  ".join(
            f"{g[m]['f']:.3f}+-{g[m]['se']:.3f}  {g[m]['f_log']:.3f}+-{g[m]['se_log']:.3f}" for m in C.MODE_NAMES[1:4]))
    w("   lin = (P_hard - P_b)/(P_hard - P_cont); log = (ln P_hard - ln P_b)/(ln P_hard - ln P_cont)")
    w("   share of the shift in ln p at fixed P_L, the analog of a dB share; joint bootstrap over failure patterns")
    w("   d   target P_L   p* hard  p* 1 bit  p* 2 bits  p* 3 bits  p* cont    1 bit          2 bits         3 bits")
    for e in res["surface_equivalent_p"]:
        flag = "" if all(e["inside_grid"]) else "   (extrapolated outside p grid)"
        w(f"  {e['d']:2d}  {e['target_p_l']:.4f}       " + "  ".join(f"{v:.4f}" for v in e["p_star"]) + "    " +
          "  ".join(f"{e['share'][j]:.3f}+-{e['se'][j]:.3f}" for j in (1, 2, 3)) + flag)
    q = res["quantizer_p0.03"]
    w(f"   quantizer at p=0.03: hard MI {q['0']['mi']:.4f}; 1 bit t={q['1']['thresholds'][0]:.3f} MI {q['1']['mi']:.4f}; "
      f"2 bits t={' '.join(f'{v:.3f}' for v in q['2']['thresholds'])} MI {q['2']['mi']:.4f}; "
      f"3 bits MI {q['3']['mi']:.4f}; continuous MI {q['cont']['mi']:.4f}")
    w("")
    w("3. MI-optimal quantizer against uniform truncation of the soft flip probability, same shots")
    w("   uniform truncation after arXiv 2411.16228, App. G: q rounded to a multiple of 2^-b")
    su = next(r for r in res["surface_bits"] if "uniform" in r)
    ru = next(r for r in res["repetition_bits"]["rows"] if "uniform" in r)
    w(f"   surface d={su['d']}, p={su['p']:.3f}, matching, {su['shots']} shots; repetition d={ru['d']}, exact ML and matching, "
      f"{ru['shots']} shots")
    w("     readout          surface P_L        P_L/P_cont      repetition ML P_L    P_L/P_cont      repetition MWPM P_L")
    for m in C.MODE_NAMES:
        s, x = su["modes"][m], ru["modes"][m]
        sr, xr = su["ratio_vs_cont"][m], ru["ratio_ml_vs_cont"][m]
        w(f"     MI-opt {m:7s}   {s['p_l']:.4f}+-{s['se']:.4f}   {sr['ratio']:.3f}+-{sr['se']:.3f}   "
          f"{x['ml']['p_l']:.5f}+-{x['ml']['se']:.5f}   {xr['ratio']:.3f}+-{xr['se']:.3f}   {x['mwpm']['p_l']:.5f}+-{x['mwpm']['se']:.5f}")
    for us, ur in zip(su["uniform"], ru["uniform"]):
        w(f"     uniform {us['bits']} bit{'s' if us['bits'] > 1 else ' '} {us['p_l']:.4f}+-{us['se']:.4f}   {us['ratio_vs_cont']['ratio']:.3f}+-{us['ratio_vs_cont']['se']:.3f}   "
          f"{ur['ml']['p_l']:.5f}+-{ur['ml']['se']:.5f}   {ur['ml_ratio_vs_cont']['ratio']:.3f}+-{ur['ml_ratio_vs_cont']['se']:.3f}   "
          f"{ur['mwpm']['p_l']:.5f}+-{ur['mwpm']['se']:.5f}")
    w("")
    rb = res["repetition_bits"]
    w(f"4. Repetition memory, exact trellis ML against matching on the same shots, p={rb['p']}, sigma={rb['sigma']}, "
      f"hard q={rb['q_hard']:.4f}")
    for r in rb["rows"]:
        w(f"   d={r['d']}, T={r['d']}, {r['shots']} shots")
        w("     mode      MI       P_L ML             P_L MWPM           MWPM - ML           MWPM/ML")
        for m in C.MODE_NAMES:
            x = r["modes"][m]
            w(f"     {m:7s}  {x['mi']:.4f}   {x['ml']['p_l']:.5f}+-{x['ml']['se']:.5f}   {x['mwpm']['p_l']:.5f}+-{x['mwpm']['se']:.5f}"
              f"   {x['mwpm_minus_ml']['diff']:+.5f}+-{x['mwpm_minus_ml']['se']:.5f}   {x['ratio_mwpm_ml']:.3f}")
        g = r["gap_fraction_ml"]
        w("     ML share, linear P_L: " + ", ".join(f"{m} {g[m]['f']:.3f}+-{g[m]['se']:.3f}" for m in C.MODE_NAMES[1:4]))
        w("     ML share, log P_L:    " + ", ".join(f"{m} {g[m]['f_log']:.3f}+-{g[m]['se_log']:.3f}" for m in C.MODE_NAMES[1:4]))
    w("")
    s = res["one_bit_sweep"]
    w(f"5. One reliability bit, threshold t on |y|, repetition d={s['d']}: ML on {s['shots_ml']} paired shots, "
      f"matching on {s['shots_mwpm']}")
    w(f"   MI-optimal t = {s['t_mi']:.4f}")
    w("     t       MI       P_L ML              ML - ML(t_MI)          P_L MWPM")
    for r in s["rows"]:
        w(f"     {r['t']:.4f}  {r['mi']:.4f}   {r['ml']['p_l']:.5f}+-{r['ml']['se']:.5f}   "
          f"{r['ml_minus_ml_at_t_mi']['diff']:+.5f}+-{r['ml_minus_ml_at_t_mi']['se']:.5f}   {r['mwpm']['p_l']:.4f}+-{r['mwpm']['se']:.4f}")
    b = s["best_minus_t_mi"]
    w(f"   lowest ML P_L at t = {s['best_t']:.2f}; difference to t_MI {b['diff']:+.5f} +- {b['se']:.5f}")
    w("")
    c = res["classical"]
    w("6. Classical counterpart, hw4 (600,300) LDPC code over BI-AWGN, R = 1/2")
    w("     mode      Shannon limit   share    BP-100 Eb/N0 at BLER 1e-2   share, joint SE   independent-SE formula")
    for m in C.MODE_NAMES:
        r = c["required_db_at_1e-2"][m]
        fb = c["fraction_bp"][m]
        w(f"     {m:7s}   {c['limits_db'][m]:.3f} dB      {c['fraction_limit'][m]:.3f}    "
          f"{r['ebn0']:.3f} +- {r['se']:.3f} dB            {fb['f']:.3f}+-{fb['se']:.3f}       +-{fb['se_independent']:.3f}")
    w(f"   closed forms: BSC {c['bsc_limit_db']:.3f} dB, BI-AWGN {c['biawgn_limit_db']:.3f} dB")
    w("   BP-100 BLER by Eb/N0:")
    for m in C.MODE_NAMES:
        x = c["bler"][m]
        w(f"     {m:7s} " + "  ".join(f"{e:.2f} dB {v:.4f}" for e, v in zip(x["ebn0"], x["bler"])) + f"  ({x['frames'][0]} frames each)")
    for h in c["hw4_bp16"]:
        w(f"   BP-16 continuous at hw4 SNR {h['snr_db']} dB: {h['k'] / h['n']:.4f} ({h['k']}/{h['n']}); "
          f"hw4 results.csv {h['hw4_errors'] / h['hw4_blocks']:.4f} ({h['hw4_errors']}/{h['hw4_blocks']})")
    w("")
    w("7. Self-check")
    for ck in res["checks"]:
        w(f"   {'PASS' if ck['pass'] else 'FAIL'}  [{ck['group']}] {ck['check']}: {ck['measured']}")
    n_fail = sum(not ck["pass"] for ck in res["checks"])
    w(f"   {len(res['checks']) - n_fail} PASS, {n_fail} FAIL")
    w("")
    w("Runtime: " + ", ".join(f"{k} {v:.0f} s" for k, v in res["seconds"].items()))
    with open(os.path.join(C.RESULTS, "results.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def draw(res):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(14, 10.5), facecolor="white")
    ax = axs.ravel()
    xb = np.arange(len(C.MODES))
    xlabels = ["hard\nb=0", "b=1", "b=2", "b=3", "cont."]

    # (a) hard threshold
    a = ax[0]
    th = res["surface_threshold"]
    p = np.array(th["p"])
    for i, d in enumerate(th["d"]):
        r = np.array(th["p_l"][i])
        se = np.sqrt(r * (1 - r) / np.array(th["shots"][i]))
        a.errorbar(p, r, yerr=2 * se, color=D_RAMP[i], marker="o", ms=5, lw=2, capsize=2, label=f"d = {d}")
    a.axvline(0.0293, color=INK, ls="--", lw=1)
    a.text(0.02935, 0.97, " published\n 2.93%", fontsize=9, color=INK, va="top", transform=a.get_xaxis_transform())
    cr = th["crossings"][-1]
    a.axvspan(cr["p"] - 2 * cr["se"], cr["p"] + 2 * cr["se"], color=BLUE, alpha=0.12, lw=0,
              label=f"crossing d={cr['d1']}/{cr['d2']}, 2 SE")
    a.set_xlabel("physical and readout flip probability p")
    a.set_ylabel("logical error rate $P_L$ per memory")
    a.set_title("(a) Hard-readout threshold, surface code", fontsize=11)
    a.grid(alpha=0.25, lw=0.6)
    a.legend(frameon=False, fontsize=8.5, loc="upper left")

    # (b) P_L against readout bits
    b = ax[1]
    s7 = next(r for r in res["surface_bits"] if r["d"] == 7 and abs(r["p"] - 0.03) < 1e-9)
    s7b = next(r for r in res["surface_bits"] if r["d"] == 7 and abs(r["p"] - 0.025) < 1e-9)
    r7 = next(r for r in res["repetition_bits"]["rows"] if r["d"] == 7)
    series = [
        ("surface d=7, p=0.03, matching", [s7["modes"][m] for m in C.MODE_NAMES], BLUE, "-", "o", True),
        ("surface d=7, p=0.025, matching", [s7b["modes"][m] for m in C.MODE_NAMES], BLUE, ":", "o", False),
        ("repetition d=7, exact ML", [r7["modes"][m]["ml"] for m in C.MODE_NAMES], ORANGE, "-", "s", True),
        ("repetition d=7, matching", [r7["modes"][m]["mwpm"] for m in C.MODE_NAMES], ORANGE, "--", "s", False)]
    for name, vals, col, ls, mk, filled in series:
        y = np.array([v["p_l"] for v in vals])
        e = np.array([v["se"] for v in vals])
        b.errorbar(xb, y, yerr=2 * e, color=col, ls=ls, marker=mk, ms=6, lw=2, capsize=2,
                   mfc=col if filled else "white", label=name)
    b.set_yscale("log")
    b.set_xticks(xb, xlabels)
    b.set_xlabel("reliability bits per syndrome readout, plus the sign bit")
    b.set_ylabel("logical error rate $P_L$ per memory, 2 SE bars")
    b.set_title("(b) Logical error against readout bits, MI-optimal quantizer", fontsize=11)
    b.grid(alpha=0.25, lw=0.6, which="both")
    b.legend(frameon=False, fontsize=8.5, loc="upper right")
    rh = r7["modes"]["hard"]["ratio_mwpm_ml"]
    r1 = r7["modes"]["1 bit"]["ratio_mwpm_ml"]
    b.annotate(f"matching/ML {rh:.2f}", (0, r7["modes"]["hard"]["mwpm"]["p_l"]), (0.3, 0.0265), fontsize=8.5,
               color=INK, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    b.annotate(f"matching/ML {r1:.2f}", (1, r7["modes"]["1 bit"]["mwpm"]["p_l"]), (1.3, 0.0215), fontsize=8.5,
               color=INK, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})

    # (c) share of the hard-to-continuous gain, in log metrics
    c = ax[2]
    rep = r7["gap_fraction_ml"]
    cls = res["classical"]
    e7 = next(e for e in res["surface_equivalent_p"] if e["d"] == 7)
    frac = [
        ("surface d=7, shift in ln p at fixed $P_L$", [{"f": f, "se": s} for f, s in zip(e7["share"], e7["se"])], BLUE, "o", "-"),
        ("surface d=7, p=0.03, in ln $P_L$", [{"f": s7["gap_fraction"][m]["f_log"], "se": s7["gap_fraction"][m]["se_log"]}
                                             for m in C.MODE_NAMES], BLUE, "o", "--"),
        ("repetition d=7, exact ML, in ln $P_L$", [{"f": rep[m]["f_log"], "se": rep[m]["se_log"]} for m in C.MODE_NAMES],
         ORANGE, "s", "-"),
        ("hw4 LDPC, BP-100, in dB at BLER $10^{-2}$", [cls["fraction_bp"][m] for m in C.MODE_NAMES], AQUA, "D", "-"),
        ("quantized channel, R=1/2 limit, in dB", [{"f": cls["fraction_limit"][m], "se": 0.0} for m in C.MODE_NAMES],
         VIOLET, "^", "-")]
    for k, (name, vals, col, mk, ls) in enumerate(frac):
        y = np.array([v["f"] for v in vals])
        e = np.array([v["se"] for v in vals])
        c.errorbar(xb + (k - 2) * 0.06, y, yerr=2 * e, color=col, marker=mk, ms=6, lw=2, ls=ls, capsize=2,
                   mfc=col if ls == "-" else "white", label=name)
    c.axhline(1.0, color=MUTED, ls=":", lw=1)
    c.axhline(0.0, color=MUTED, ls=":", lw=1)
    c.axvline(2, color=INK, ls="--", lw=1)
    c.text(2.07, 0.45, "3-bit ADC,\nsign + 2 bits,\nclassical rule", fontsize=8.5, color=INK)
    c.set_xticks(xb, xlabels)
    c.set_ylim(-0.05, 1.08)
    c.set_xlabel("reliability bits per readout, plus the sign bit")
    c.set_ylabel("share of hard-to-continuous gain, log scale metrics")
    c.set_title("(c) Soft gain recovered against readout bits", fontsize=11)
    c.grid(alpha=0.25, lw=0.6)
    c.legend(frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 0.03))

    # (d) MI-optimal against uniform truncation
    dd = ax[3]
    xs_mi = np.arange(4)
    xs_u = np.array([0] + [u["bits"] for u in s7["uniform"]])
    ser = [
        ("surface d=7, p=0.03, MI-optimal", xs_mi, [s7["ratio_vs_cont"][m] for m in C.MODE_NAMES[:4]], BLUE, "-", "o", True),
        ("surface d=7, p=0.03, uniform truncation", xs_u,
         [s7["ratio_vs_cont"]["hard"]] + [u["ratio_vs_cont"] for u in s7["uniform"]], BLUE, "--", "o", False),
        ("repetition d=7, ML, MI-optimal", xs_mi, [r7["ratio_ml_vs_cont"][m] for m in C.MODE_NAMES[:4]], ORANGE, "-", "s", True),
        ("repetition d=7, ML, uniform truncation", xs_u,
         [r7["ratio_ml_vs_cont"]["hard"]] + [u["ml_ratio_vs_cont"] for u in r7["uniform"]], ORANGE, "--", "s", False)]
    for name, xs, vals, col, ls, mk, filled in ser:
        y = np.array([v["ratio"] for v in vals])
        e = np.array([v["se"] for v in vals])
        dd.errorbar(xs, y, yerr=2 * e, color=col, ls=ls, marker=mk, ms=6, lw=2, capsize=2,
                    mfc=col if filled else "white", label=name)
    dd.axhline(1.0, color=MUTED, ls=":", lw=1)
    dd.set_xticks(np.arange(9), ["hard\nb=0"] + [str(v) for v in range(1, 9)])
    dd.set_xlabel("reliability bits b per readout, plus the sign bit")
    dd.set_ylabel("$P_L(b)\\,/\\,P_L$(continuous), 2 SE bars")
    dd.set_title("(d) MI-optimal quantizer against uniform truncation of q", fontsize=11)
    dd.grid(alpha=0.25, lw=0.6)
    dd.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(C.RESULTS, "figure.png"), dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
