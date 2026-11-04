import json, os
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(D, "accounting.json")))
rows, cont = J["rows"], J["continuous_mi"]
for name in cont:
    R = {r["arm"]: r for r in rows if r["setting"] == name}
    mc = cont[name]
    print(f"\n== {name}  cont {mc:.6f}")
    cal_err = max(abs(R[a]["gmi_opt"] - R[a]["mi"]) for a in R if not a.startswith("ur"))
    s_err = max(abs(R[a]["s_star"] - 1) for a in R if not a.startswith("ur"))
    print(f"calibrated arms: max|GMI*-MI|={cal_err:.2e} max|s*-1|={s_err:.2e}")
    for tgt in ("mi1", "mi2", "mi3"):
        m = R[tgt]["mi"]
        def first(prefix, key, bs):
            for b in bs:
                if R[f"{prefix}{b}"][key] >= m:
                    return b
            return None
        print(f" reach {tgt} MI {m:.6f}: uc b={first('uc','mi',range(1,9))} us b={first('us','mi',range(1,5))}"
              f" ur GMI(1) b={first('ur','gmi_s1',range(1,9))} ur GMI* b={first('ur','gmi_opt',range(1,9))}")
    print(" b  gapfrac_cont: hard->x share; ur(1) loss split vs cont: binning, scale-fixable, per-bin calib; calib share")
    for b in range(1, 9):
        ur, uc = R[f"ur{b}"], R[f"uc{b}"]
        tot = mc - ur["gmi_s1"]
        binning = mc - uc["mi"]
        scale = ur["gmi_opt"] - ur["gmi_s1"]
        perbin = uc["mi"] - ur["gmi_opt"]
        line = (f" {b}  ur(1) {ur['gmi_s1']:.6f} uc {uc['mi']:.6f}  tot {tot:.6f} = bin {binning:.6f} + scale {scale:.6f}"
                f" + perbin {perbin:.6f}; calib share {(scale+perbin)/tot:.3f}; ur-uc gap {uc['mi']-ur['gmi_s1']:.6f}"
                f" of which scale {scale/(uc['mi']-ur['gmi_s1']):.3f}")
        if b <= 4:
            mi = R[f"mi{b}"]["mi"]
            line += f" | mi{b}-ur{b}(1) {mi-ur['gmi_s1']:.6f}: levels {mi-uc['mi']:.6f} calib {uc['mi']-ur['gmi_s1']:.6f} ({(uc['mi']-ur['gmi_s1'])/(mi-ur['gmi_s1']):.3f})"
        print(line)
    print(" ur zero bin P, cal LLR; outer bin P, stored, cal")
    for b in range(1, 9):
        ur = R[f"ur{b}"]
        print(f"  ur{b} zero P={ur['zero_bin_P']:.4f} cal={ur['zero_bin_cal']:.4f} | outer P={ur['outer_bin_P']:.4f} sto={ur['outer_bin_stored']:.4f} cal={ur['outer_bin_cal']:.4f} | max P*|dw|={ur['max_P_abs_dw']:.4f}")
    hard = R["hard"]["mi"]
    print(" share of hard->cont MI gap, quantized MI:", " ".join(f"{a}:{(R[a]['mi']-hard)/(mc-hard):.3f}" for a in ["mi1","mi2","mi3","mi4","uc4","uc5","uc6","us2","us3","us4"]))
    print(" share of hard->cont, ur GMI(1):", " ".join(f"ur{b}:{(R[f'ur{b}']['gmi_s1']-hard)/(mc-hard):.3f}" for b in range(1,9)))
