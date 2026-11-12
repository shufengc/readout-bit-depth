"""Compare two results.json files written by feasibility/readout-bit-depth/report.py.

  python experiments/compare_results.py identical A B
      Every number and string, runtimes and the worker count excepted. Exit status 1 on any difference.
  python experiments/compare_results.py convention A B
      Headline quantities side by side, for two runs under different round conventions.
"""
import json
import sys

import numpy as np

SKIP = {"seconds", "workers"}


def leaves(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k not in SKIP:
                yield from leaves(v, f"{path}/{k}")
    elif isinstance(obj, list):
        yield (f"{path}#len", len(obj))
        for i, v in enumerate(obj):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield (path, obj)


def identical(a, b):
    la, lb = dict(leaves(a)), dict(leaves(b))
    keys = sorted(set(la) | set(lb))
    diffs = []
    for k in keys:
        x, y = la.get(k, "<missing>"), lb.get(k, "<missing>")
        if isinstance(x, float) and isinstance(y, float):
            if not (x == y or (np.isnan(x) and np.isnan(y))):
                diffs.append((k, x, y))
        elif x != y:
            diffs.append((k, x, y))
    print(f"compared {len(keys)} leaves, runtimes and worker count excluded; {len(diffs)} differ")
    for k, x, y in diffs[:40]:
        print(f"  {k}: {x!r} -> {y!r}")
    return 1 if diffs else 0


def convention(a, b):
    L = []
    w = L.append
    w(f"A: {a['model']['noise']}")
    w(f"B: {b['model']['noise']}")
    w("")
    w("Hard-readout threshold crossings, surface code, matching")
    for ca, cb in zip(a["surface_threshold"]["crossings"], b["surface_threshold"]["crossings"]):
        w(f"  d={ca['d1']}/{ca['d2']}:  A {ca['p']:.4f} +- {ca['se']:.4f}   B {cb['p']:.4f} +- {cb['se']:.4f}")
    w("")
    w("Surface code, P_L(b) / P_L(cont) on paired shots, A then B")
    w("   d   p       hard            1 bit           2 bits          3 bits          P_L cont")
    for ra, rb in zip(a["surface_bits"], b["surface_bits"]):
        cells = "  ".join(f"{ra['ratio_vs_cont'][m]['ratio']:.3f} {rb['ratio_vs_cont'][m]['ratio']:.3f}"
                          for m in ("hard", "1 bit", "2 bits", "3 bits"))
        w(f"  {ra['d']:2d}  {ra['p']:.3f}   {cells}    {ra['modes']['cont']['p_l']:.4f} {rb['modes']['cont']['p_l']:.4f}")
    w("")
    w("Surface code, share of the shift in ln p at fixed P_L, A then B")
    for ea, eb in zip(a["surface_equivalent_p"], b["surface_equivalent_p"]):
        w(f"  d={ea['d']}:  " + "   ".join(
            f"{m} {ea['share'][j]:.3f}+-{ea['se'][j]:.3f} {eb['share'][j]:.3f}+-{eb['se'][j]:.3f}"
            for j, m in ((1, "1 bit"), (2, "2 bits"), (3, "3 bits"))))
    w("")
    sa = next(r for r in a["surface_bits"] if "uniform" in r)
    sb = next(r for r in b["surface_bits"] if "uniform" in r)
    ra = next(r for r in a["repetition_bits"]["rows"] if "uniform" in r)
    rb = next(r for r in b["repetition_bits"]["rows"] if "uniform" in r)
    w(f"MI-optimal against uniform truncation, P_L / P_L(cont): surface d={sa['d']} p={sa['p']}, repetition d={ra['d']} ML")
    w("  readout       surface A  surface B  repetition A  repetition B")
    for m in ("hard", "1 bit", "2 bits", "3 bits"):
        w(f"  MI {m:7s}    {sa['ratio_vs_cont'][m]['ratio']:.3f}      {sb['ratio_vs_cont'][m]['ratio']:.3f}      "
          f"{ra['ratio_ml_vs_cont'][m]['ratio']:.3f}         {rb['ratio_ml_vs_cont'][m]['ratio']:.3f}")
    for ua, ub, xa, xb in zip(sa["uniform"], sb["uniform"], ra["uniform"], rb["uniform"]):
        w(f"  uniform {ua['bits']}     {ua['ratio_vs_cont']['ratio']:.3f}      {ub['ratio_vs_cont']['ratio']:.3f}      "
          f"{xa['ml_ratio_vs_cont']['ratio']:.3f}         {xb['ml_ratio_vs_cont']['ratio']:.3f}")
    for tag, s in (("A", sa), ("B", sb)):
        mi2 = s["ratio_vs_cont"]["2 bits"]["ratio"]
        match = next((u["bits"] for u in s["uniform"] if u["ratio_vs_cont"]["ratio"] <= mi2), None)
        w(f"  {tag}: smallest uniform bit count at or below the MI-optimal 2-bit ratio on the surface code: {match}")
    w("")
    w("Repetition memory, exact ML P_L and matching over ML, A then B")
    for xa, xb in zip(a["repetition_bits"]["rows"], b["repetition_bits"]["rows"]):
        w(f"  d={xa['d']}:  " + "   ".join(
            f"{m} {xa['modes'][m]['ml']['p_l']:.5f} {xb['modes'][m]['ml']['p_l']:.5f} "
            f"(x{xa['modes'][m]['ratio_mwpm_ml']:.3f} x{xb['modes'][m]['ratio_mwpm_ml']:.3f})"
            for m in ("hard", "1 bit", "2 bits", "cont")))
        ga, gb = xa["gap_fraction_ml"], xb["gap_fraction_ml"]
        w("        ML share, log P_L: " + "   ".join(
            f"{m} {ga[m]['f_log']:.3f} {gb[m]['f_log']:.3f}" for m in ("1 bit", "2 bits", "3 bits")))
    w("")
    oa, ob = a["one_bit_sweep"], b["one_bit_sweep"]
    w(f"1-bit threshold sweep, repetition d={oa['d']}: MI-optimal t {oa['t_mi']:.4f}")
    w(f"  A: lowest ML P_L at t = {oa['best_t']:.2f}, minus P_L(t_MI) {oa['best_minus_t_mi']['diff']:+.5f} +- {oa['best_minus_t_mi']['se']:.5f}")
    w(f"  B: lowest ML P_L at t = {ob['best_t']:.2f}, minus P_L(t_MI) {ob['best_minus_t_mi']['diff']:+.5f} +- {ob['best_minus_t_mi']['se']:.5f}")
    w("")
    ca, cb = a["classical"]["required_db_at_1e-2"], b["classical"]["required_db_at_1e-2"]
    w("Classical hw4 LDPC, Eb/N0 at BLER 1e-2, independent of the round convention: " + ", ".join(
        f"{m} {ca[m]['ebn0']:.3f}/{cb[m]['ebn0']:.3f}" for m in ca))
    w("")
    for tag, r in (("A", a), ("B", b)):
        fails = [c for c in r["checks"] if not c["pass"]]
        w(f"Self-check {tag}: {len(r['checks']) - len(fails)} pass, {len(fails)} fail")
        for c in fails:
            w(f"  FAIL [{c['group']}] {c['check']}: {c['measured']}")
    print("\n".join(L))
    return 0


def main():
    mode, pa, pb = sys.argv[1:4]
    with open(pa) as fh:
        a = json.load(fh)
    with open(pb) as fh:
        b = json.load(fh)
    sys.exit(identical(a, b) if mode == "identical" else convention(a, b))


if __name__ == "__main__":
    main()
