"""Compare against the saved prototype numbers and emit compact rows."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
saved = json.load(open("/Users/shufengc/Desktop/ELEN6887/project/feasibility/readout-bit-depth/out/surface.json"))
row = [r for r in saved["bits"] if r["uniform_bits"]][0]
k = np.array(row["tally"]["k"]); x = np.array(row["tally"]["x"]); n = row["tally"]["n"]
names = ["hard", "mi1", "mi2", "mi3", "cont"] + [f"ur{b}" for b in row["uniform_bits"]]
ic = names.index("cont")
def saved_stats(a):
    i = names.index(a); B = k[i] / n; S = k[ic] / n
    both = (k[i] + k[ic] - x[i, ic]) / 2 / n
    R = B / S
    rse = np.sqrt(max((B + R**2 * S - 2 * R * both) / S**2, 0) / n)
    return B, np.sqrt(B * (1 - B) / n), R, rse
for mode in ("repro", "full"):
    r = json.load(open(os.path.join(HERE, f"result_{mode}.json")))
    st = r["cells"]["7"]
    print(f"{mode} d=7 n={st['n']} vs saved n={n}")
    for a in ("hard", "mi1", "mi2", "mi3", "cont", "ur4", "ur6"):
        if a not in st["arms"]:
            continue
        s = st["arms"][a]; B, se, R, rse = saved_stats(a)
        z = (s["p_l"] - B) / np.hypot(s["se"], se)
        zr = (s["ratio_to_cont"] - R) / np.hypot(s["ratio_se"], rse) if a != "cont" else 0
        print(f"  {a:5s} P_L {s['p_l']:.5f}+-{s['se']:.5f} saved {B:.5f}+-{se:.5f} z {z:+.2f} | "
              f"ratio {s['ratio_to_cont']:.4f}+-{s['ratio_se']:.4f} saved {R:.4f}+-{rse:.4f} z {zr:+.2f}")
full = json.load(open(os.path.join(HERE, "result_full.json")))
extra = json.load(open(os.path.join(HERE, "result_extra_b5.json")))
rows = []
for d in ("7", "5"):
    st = full["cells"][d]
    setting = f"surface d={d} p=0.03 sigma={full['sigma']:.4f} matching T=d"
    for a in full["arms"]:
        s = st["arms"][a]; m = full["meta"][a]
        rows.append(dict(setting=setting, arm=a, bits=m["bits"], levels=m["levels"], shots=st["n"],
                         p_l=round(s["p_l"], 5), se=round(s["se"], 5), ratio_to_cont=round(s["ratio_to_cont"], 4),
                         paired_diff_vs_cont=round(s["diff_vs_cont"], 5), paired_diff_se=round(s["diff_se"], 5)))
    for a in ("uc5", "ur5"):
        s = extra[d]["arms"][a]
        rows.append(dict(setting=setting + " extra arm, same shots", arm=a, bits=5, levels=s["levels"], shots=st["n"],
                         p_l=round(s["p_l"], 5), se=round(s["se"], 5), ratio_to_cont=round(s["ratio_to_cont"], 4),
                         paired_diff_vs_cont=round(s["diff_vs_cont"], 5), paired_diff_se=round(s["diff_se"], 5)))
json.dump(rows, open(os.path.join(HERE, "rows.json"), "w"))
print(json.dumps(rows))
