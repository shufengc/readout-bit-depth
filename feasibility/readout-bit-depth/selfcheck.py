"""Self-check: construction invariants recomputed here, and reference numbers read from out/*.json.
Prints PASS or FAIL per check, writes out/checks.json, exits 1 if any check fails."""
import os
import sys

import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from classical import load_hw4

CHECKS = []


def check(group, name, expected, measured, ok):
    CHECKS.append({"group": group, "check": name, "expected": expected, "measured": measured, "pass": bool(ok)})
    print(f"{'PASS' if ok else 'FAIL'}  [{group}] {name}: expected {expected}; measured {measured}")


def within(x, ref, tol):
    return abs(x - ref) <= tol


def ref_rate(name, mine, se_mine, ref, n_ref, k=3.0, group="reference", unit="shots"):
    """Compare a measured rate with a spec rate measured on n_ref shots, within k combined SE."""
    se_ref = np.sqrt(ref * (1 - ref) / n_ref)
    se = np.hypot(se_mine, se_ref)
    check(group, name, f"{ref:.4f} on {n_ref} {unit}, within {k:g} combined SE",
          f"{mine:.4f} +- {se_mine:.4f}, {(mine - ref) / se:+.1f} SE", abs(mine - ref) <= k * se)


def invariants():
    rng = np.random.default_rng(7)
    g = "construction"
    # sigma rule and its direction
    for p in [0.01, 0.03, 0.06]:
        s = C.sigma_for_flip(p)
        y = 1 + s * rng.standard_normal(2_000_000)
        emp = float(np.mean(y < 0))
        se = np.sqrt(p * (1 - p) / y.size)
        check(g, f"sigma = 1/Q^-1(p) gives hard flip probability p, p={p}",
              f"Q(1/sigma) = {p}, sample within 4 SE",
              f"sigma {s:.4f}, Q(1/sigma) {norm.sf(1 / s):.6f}, sample {emp:.5f}",
              within(norm.sf(1 / s), p, 1e-12) and abs(emp - p) < 4 * se and s > 0)
    check(g, "literal spec formula 1/Q^-1(1-p) has the wrong sign; code equals 1/Phi^-1(1-p)",
          "1/Q^-1(1-p) < 0 and code sigma = 1/norm.ppf(1-p)",
          f"1/Q^-1(0.97) = {1 / norm.isf(0.97):.4f}, code {C.sigma_for_flip(0.03):.4f}",
          1 / norm.isf(0.97) < 0 and within(C.sigma_for_flip(0.03), 1 / norm.ppf(0.97), 1e-12))

    # per-bin LLR = log P(bin|correct)/P(bin|flipped), checked against samples
    p = 0.03
    s = C.sigma_for_flip(p)
    x = rng.integers(0, 2, 4_000_000)
    y = (1 - 2 * x) + s * rng.standard_normal(x.size)
    for b in [0, 1, 2, 3]:
        thr, wl, _ = C.quantizer(s, b)
        k = np.searchsorted(thr, np.abs(y))
        correct = np.sign(y) == (1 - 2 * x)
        worst = 0.0
        for j in range(len(wl)):
            nc, nf = np.sum(correct & (k == j)), np.sum(~correct & (k == j))
            emp = np.log(nc / nf)
            se = np.sqrt(1 / nc + 1 / nf)
            worst = max(worst, abs(emp - wl[j]) / se)
        mono = bool(np.all(np.diff(wl) > 0)) and wl[0] > 0
        hard_ok = b != 0 or within(wl[0], np.log((1 - p) / p), 1e-9)
        check(g, f"bin LLR table matches sampled log P(bin|correct)/P(bin|flipped), b={b}",
              "every bin within 4 SE, LLR positive and increasing" + (", hard LLR = log((1-p)/p)" if b == 0 else ""),
              f"LLR {np.round(wl, 3).tolist()}, worst {worst:.1f} SE", worst < 4 and mono and hard_ok)
    mis = [C.readout_mi(s, m) for m in C.MODES]
    check(g, "quantized MI increases with b and stays below the continuous MI",
          "MI_0 < MI_1 < MI_2 < MI_3 < MI_cont", np.round(mis, 5).tolist(), bool(np.all(np.diff(mis) > 0)))

    # uniform truncation baseline: q rounded to a multiple of 2^-b, zero bin held at its midpoint
    yy = y[:200_000]
    q = np.exp(-np.logaddexp(0, np.abs(2 * yy / s ** 2)))
    ok, worst_lv = True, 0
    for b in C.UNIFORM_BITS:
        step = 2.0 ** -b
        qb = C.uniform_q(q, b)
        zero = q < step / 2
        on_grid = np.allclose(qb[~zero] / step, np.round(qb[~zero] / step))
        near = np.all(np.abs(qb[~zero] - q[~zero]) <= step / 2 + 1e-15)
        zero_ok = np.all(qb[zero] == step / 4)
        L = C.uniform_llr(yy, s, b)
        sign_ok = np.all((L == 0) | (np.sign(L) == np.sign(yy)))
        order = np.argsort(np.abs(yy))
        mono = np.all(np.diff(np.abs(L[order])) >= -1e-12)
        levels = len(np.unique(qb))
        worst_lv = max(worst_lv, levels - 2 ** b)
        ok &= on_grid and near and zero_ok and sign_ok and mono and levels <= 2 ** b
    check(g, "uniform truncation: q rounded to a multiple of 2^-b, zero bin at 2^-(b+2), b=1..8",
          "levels on the grid within half a step, zero bin at its midpoint, at most 2^b levels, |L| nondecreasing in |y|",
          f"all conditions hold: {bool(ok)}, levels minus 2^b at most {worst_lv}", ok)

    # hypergraph-product planar code parameters
    rows = []
    ok = True
    for d in [3, 5, 7, 9, 11]:
        HX, HZ, lz, lx = C.planar_code(d)
        n = HZ.shape[1]
        k = n - C.m2.rank(HX) - C.m2.rank(HZ)
        dx, dz = C.graph_distance(HZ, lz), C.graph_distance(HX, lx)
        comm = not (HX.astype(int) @ HZ.T % 2).any()
        orient = not (HX.astype(int) @ lz % 2).any() and not (HZ.astype(int) @ lx % 2).any() and int(lz @ lx) % 2 == 1
        ok &= comm and orient and n == d * d + (d - 1) ** 2 and k == 1 and dx == d and dz == d
        rows.append(f"[[{n},{k},{min(dx, dz)}]]")
    check(g, "hypergraph product of repetition codes is [[d^2+(d-1)^2,1,d]], d=3..11",
          "[[13,1,3]] [[41,1,5]] [[85,1,7]] [[145,1,9]] [[221,1,11]], HX HZ^T = 0, HX lz = 0, HZ lx = 0, lz.lx = 1",
          " ".join(rows), ok)

    # phenomenological model: faults reproduce detectors and the observable
    for label, (HZ, lz), T in [("surface d=5", C.planar_code(5)[1:3], 5), ("repetition d=7", C.repetition_memory_code(7), 7)]:
        mc, n = HZ.shape
        H, F = C.spacetime(HZ, lz, T)
        p = 0.04
        flips, y, final, det, truth = C.sample(rng, HZ, lz, T, p, C.sigma_for_flip(p), 3000)
        e = np.bitwise_xor.accumulate(flips, axis=1)
        s_true = (e.astype(int) @ HZ.T.astype(int)) % 2
        meas_flip = (y < 0).astype(int) ^ s_true[:, :T]
        fault = np.concatenate([flips.reshape(3000, -1), meas_flip.reshape(3000, -1)], axis=1)
        det_ok = np.array_equal((H @ fault.T % 2).T, det)
        obs_ok = np.array_equal((F @ fault.T % 2).ravel(), truth)
        final_ok = np.array_equal(final, s_true[:, -1]) and H.shape[0] == (T + 1) * mc
        check(g, f"{label}: T noisy rounds plus perfect final round, observable from final data state",
              "H f = detectors, F f = lz . e_final, (T+1) mc detectors, final syndrome exact",
              f"detectors {det_ok}, observable {obs_ok}, final round {final_ok}", det_ok and obs_ok and final_ok)

    # matching edge weights: data log((1-p)/p), measurement the per-shot bin LLR
    HX, HZ, lz, lx = C.planar_code(5)
    mc, n = HZ.shape
    T, p = 5, 0.03
    H, F = C.spacetime(HZ, lz, T)
    s = C.sigma_for_flip(p)
    _, y, _, det, _ = C.sample(rng, HZ, lz, T, p, s, 1)
    tab = C.quantizer(s, 2)[:2]
    L = np.abs(C.signed_llr(y, s, 2, tab)).reshape(-1)
    w = np.concatenate([np.full(H.shape[1] - L.size, np.log((1 - p) / p)), L])
    M = C.pymatching.Matching.from_check_matrix(H, weights=w, faults_matrix=F)
    worst = 0.0
    for t in range(T):
        for c in range(mc):
            worst = max(worst, abs(M.get_edge_data(t * mc + c, (t + 1) * mc + c)["weight"] - L[t * mc + c]))
    j2 = int(np.nonzero(HZ.sum(0) == 2)[0][0])          # a data qubit inside the lattice
    r = np.nonzero(HZ[:, j2])[0]
    wd = M.get_edge_data(int(r[0]), int(r[1]))["weight"]
    check(g, "matching weights: measurement edge = per-shot bin LLR, data edge = log((1-p)/p)",
          f"max |w - LLR| < 1e-9 over {T * mc} measurement edges, data edge {np.log((1 - p) / p):.4f}",
          f"max diff {worst:.1e}, data edge {wd:.4f}", worst < 1e-9 and within(wd, np.log((1 - p) / p), 1e-9))

    # exact trellis ML against brute-force coset enumeration
    for d, T, p, kind, shots in [(3, 3, 0.12, "hard q=0.10", 300), (3, 3, 0.12, "continuous sigma=0.6", 300),
                                 (3, 5, 0.10, "2-bit sigma=0.7", 200), (5, 3, 0.10, "continuous sigma=0.6", 200)]:
        HZ, lz = C.repetition_memory_code(d)
        sig = 0.7 if "0.7" in kind else 0.6
        flips, y, final, det, truth = C.sample(rng, HZ, lz, T, p, sig, shots)
        if kind.startswith("hard"):
            q = 0.10
            e = np.bitwise_xor.accumulate(flips, axis=1)
            st = ((e.astype(int) @ HZ.T.astype(int)) % 2)[:, :T]
            obs = st ^ (rng.random(st.shape) < q)
            L = (1 - 2 * obs) * np.log((1 - q) / q)
        elif kind.startswith("2-bit"):
            L = C.signed_llr(y, sig, 2, C.quantizer(sig, 2)[:2])
        else:
            L = C.signed_llr(y, sig, "cont")
        a, bf = C.trellis_ml(d, p, L, final), C.brute_force_ml(d, T, p, L, final)
        agree = float(np.mean((a > 0) == (bf > 0)))
        dmax = float(np.max(np.abs(a - bf)))
        check(g, f"trellis ML equals brute-force coset ML, d={d}, T={T}, {kind}",
              f"agreement 1.0000 on {shots} syndromes, log-odds equal to 1e-9",
              f"agreement {agree:.4f}, max log-odds diff {dmax:.1e}", agree == 1.0 and dmax < 1e-9)

    # hw4 code
    Hc = load_hw4().toarray().astype(np.uint8)
    cw, rw = Hc.sum(0), Hc.sum(1)
    overlap = Hc.astype(int) @ Hc.T.astype(int)
    np.fill_diagonal(overlap, 0)
    rank = C.m2.rank(Hc)
    check(g, "hw4 parity-check matrix: (600,300), (3,6)-regular, rank 300, no 4-cycles",
          "shape (300, 600), column weight 3, row weight 6, rank 300, max row overlap 1",
          f"shape {Hc.shape}, column weights {sorted(set(cw.tolist()))}, row weights {sorted(set(rw.tolist()))}, "
          f"rank {rank}, max overlap {overlap.max()}",
          Hc.shape == (300, 600) and set(cw) == {3} and set(rw) == {6} and rank == 300 and overlap.max() <= 1)


def references():
    g = "reference"
    sf = C.load_json("surface.json")
    q = sf["quantizer_p0.03"]
    got = (q["0"]["mi"], q["1"]["thresholds"][0], q["1"]["mi"], q["2"]["thresholds"], q["2"]["mi"])
    ok = (within(got[0], 0.8056, 1e-3) and within(got[1], 0.395, 1e-3) and within(got[2], 0.8695, 1e-3)
          and np.allclose(got[3], [0.178, 0.389, 0.700], atol=1.5e-3) and within(got[4], 0.8825, 1e-3))
    check(g, "MI-optimal quantizer at p=0.03",
          "hard MI 0.8056; 1 bit t 0.395, MI 0.8695; 2 bits t 0.178 0.389 0.700, MI 0.8825",
          f"hard MI {got[0]:.4f}; 1 bit t {got[1]:.3f}, MI {got[2]:.4f}; 2 bits t "
          f"{' '.join(f'{v:.3f}' for v in got[3])}, MI {got[4]:.4f}", ok)

    th = sf["threshold"]
    for c in th["crossings"]:
        if c["d1"] >= 7:
            check(g, f"hard-readout threshold crossing d={c['d1']}/{c['d2']} near the published 2.93 percent",
                  "0.0293 +- 0.0010", f"{c['p']:.4f} +- {c['se']:.4f}", within(c["p"], 0.0293, 0.0010))

    bits = {(r["d"], round(r["p"], 4)): C.tally_from_json(r["tally"]) for r in sf["bits"]}
    t = bits[(7, 0.03)]
    h, hse = C.rate(t, 0)
    check(g, "surface d=7 p=0.03 hard P_L", "0.0785 +- 0.004", f"{h:.4f} +- {hse:.4f}", within(h, 0.0785, 0.004))
    f1, f1se = C.gap_fraction(t, 0, 1, 4)
    check(g, "surface d=7 p=0.03: 1 bit recovers 70 to 90 percent of the hard-to-continuous gap",
          "0.70 to 0.90", f"{f1:.3f} +- {f1se:.3f}", 0.70 <= f1 <= 0.90)
    f2, f2se = C.gap_fraction(t, 0, 2, 4)
    check(g, "surface d=7 p=0.03: 2 bits recover about 95 percent", "0.90 to 1.00",
          f"{f2:.3f} +- {f2se:.3f}", 0.90 <= f2 <= 1.0)
    for j, ref in [(0, 0.0785), (1, 0.0421), (2, 0.0360), (4, 0.0340)]:
        ref_rate(f"surface d=7 p=0.03 {C.MODE_NAMES[j]} P_L against the spec table", *C.rate(t, j), ref, 20000)
    for j, ref in [(0, 0.0809), (1, 0.0559), (2, 0.0534), (4, 0.0507)]:
        ref_rate(f"surface d=5 p=0.03 {C.MODE_NAMES[j]} P_L against the spec table", *C.rate(bits[(5, 0.03)], j), ref, 20000)
    rr = [C.rate(bits[(d, 0.035)], 4) for d in (3, 5, 7, 9)]
    zs = [(a[0] - b[0]) / np.hypot(a[1], b[1]) for a, b in zip(rr[:-1], rr[1:])]
    check(g, "continuous readout at p=0.035 falls with d for d=3,5,7,9; consistent with the soft UF threshold "
          "3.665 percent of arXiv 2107.13589, Table 1, which is the external support for a soft threshold above 3.5 percent",
          "P(d=3) > P(d=5) > P(d=7) > P(d=9), each step beyond 2 SE",
          " > ".join(f"{a[0]:.4f}" for a in rr) + ", steps " + ", ".join(f"{z:.1f}" for z in zs) + " SE",
          all(z > 2 for z in zs))
    th_d = th["d"]
    jp = th["p"].index(0.030)
    for d in (3, 5, 7, 9):
        i = th_d.index(d)
        ks, ns = th["k"][i][jp], th["n"][i][jp]
        r0, s0 = ks / ns, np.sqrt(ks / ns * (1 - ks / ns) / ns)
        r1, s1 = C.rate(bits[(d, 0.03)], 0)
        z = (r1 - r0) / np.hypot(s0, s1)
        check(g, f"surface d={d} p=0.03 hard P_L: bit sweep against the independent threshold-sweep shots",
              "same model and graph, within 3 combined SE", f"{r1:.4f} +- {s1:.4f} against {r0:.4f} +- {s0:.4f}, {z:+.1f} SE",
              abs(z) <= 3)

    # delta-method SE of the log share against a joint bootstrap of the failure patterns
    row7 = next(r for r in sf["bits"] if r["d"] == 7 and abs(r["p"] - 0.03) < 1e-9)
    ks = C.resample_k(row7["patterns"], np.random.default_rng(11), 4000, cols=range(5))
    for j in (1, 2):
        g_d, se_d = C.gap_fraction_log(t, 0, j, 4)
        gb = (np.log(ks[:, 0]) - np.log(ks[:, j])) / (np.log(ks[:, 0]) - np.log(ks[:, 4]))
        f_d, sf_d = C.gap_fraction(t, 0, j, 4)
        fb = (ks[:, 0] - ks[:, j]) / (ks[:, 0] - ks[:, 4])
        check("construction", f"surface d=7 p=0.03 {C.MODE_NAMES[j]}: delta-method share SE against a joint pattern bootstrap",
              "linear and log SE within 15 percent of the bootstrap SE",
              f"linear {sf_d:.4f} vs {np.std(fb):.4f}, log {se_d:.4f} vs {np.std(gb):.4f}",
              abs(sf_d / np.std(fb) - 1) < 0.15 and abs(se_d / np.std(gb) - 1) < 0.15)

    # share metrics: the 2-bit share holds under every metric; the 1-bit share depends on the metric
    for d in (5, 7, 9):
        tt = bits[(d, 0.03)]
        f2, _ = C.gap_fraction(tt, 0, 2, 4)
        g2, _ = C.gap_fraction_log(tt, 0, 2, 4)
        check(g, f"surface d={d} p=0.03: 2 bits recover at least 90 percent of the gain in linear and in log P_L",
              "both shares >= 0.90", f"linear {f2:.3f}, log {g2:.3f}", f2 >= 0.90 and g2 >= 0.90)

    # uniform truncation baseline against the MI-optimal quantizer, same shots
    nmu = len(C.MODES)
    ub = row7["uniform_bits"]
    j8, j5, j2 = nmu + ub.index(8), nmu + ub.index(5), nmu + ub.index(2)
    dl8, se8 = C.diff(t, j8, 2)
    check(g, "surface d=7 p=0.03: uniform truncation at 8 bits beats the MI-optimal 2-bit quantizer, so the uniform "
          "curve converges toward continuous readout as in arXiv 2411.16228", "P_MI2 - P_uniform8 > 3 paired SE",
          f"{-dl8:+.4f} +- {se8:.4f}", -dl8 > 3 * se8)
    dl5, se5 = C.diff(t, j5, 2)
    check(g, "surface d=7 p=0.03: uniform truncation at 5 bits is still worse than the MI-optimal 2-bit quantizer",
          "P_uniform5 - P_MI2 > 3 paired SE", f"{dl5:+.4f} +- {se5:.4f}", dl5 > 3 * se5)
    dl2, se2 = C.diff(t, j2, 2)
    check(g, "surface d=7 p=0.03: uniform truncation at 2 bits is worse than the MI-optimal 2-bit quantizer",
          "P_uniform2 - P_MI2 > 3 paired SE", f"{dl2:+.4f} +- {se2:.4f}", dl2 > 3 * se2)

    rp = C.load_json("repetition.json")
    nm = len(C.MODES)
    worst = -np.inf
    for row in rp["bits"]:
        t = C.tally_from_json(row["tally"])
        for j in range(nm):
            dlt, se = C.diff(t, j, nm + j)
            worst = max(worst, dlt / se if se > 0 else 0)
    check(g, "repetition memory: ML never worse than matching on the same shots, d=5,7,9, every b",
          "P_ML - P_MWPM < 2 paired SE in all 15 rows", f"largest (P_ML - P_MWPM)/SE = {worst:.1f}", worst < 2)
    t7 = C.tally_from_json(next(r for r in rp["bits"] if r["d"] == 7)["tally"])
    dlt, se = C.diff(t7, nm, 0)
    check(g, "repetition d=7 hard readout: matching loses to ML by a resolved degeneracy gap",
          "P_MWPM - P_ML > 2 paired SE", f"{dlt:.4f} +- {se:.4f}, {dlt / se:.1f} SE", dlt > 2 * se)
    r7row = next(r for r in rp["bits"] if r["d"] == 7)
    nu = len(r7row["uniform_bits"])
    j8 = 2 * nm + r7row["uniform_bits"].index(8)
    j2 = 2 * nm + r7row["uniform_bits"].index(2)
    dl8, se8 = C.diff(t7, j8, nm - 1)
    check(g, "repetition d=7 exact ML: uniform truncation at 8 bits matches continuous readout",
          "|P_uniform8 - P_cont| < 3 paired SE", f"{dl8:+.5f} +- {se8:.5f}", abs(dl8) < 3 * se8)
    dl2, se2 = C.diff(t7, j2, 2)
    check(g, "repetition d=7 exact ML: uniform truncation at 2 bits is worse than the MI-optimal 2-bit quantizer",
          "P_uniform2 - P_MI2 > 3 paired SE", f"{dl2:+.5f} +- {se2:.5f}", dl2 > 3 * se2)
    check(g, "repetition d=7 hard flip probability for sigma=0.6", "q = Q(1/0.6) = 0.0478",
          f"{rp['q_hard']:.4f}", within(rp["q_hard"], 0.0478, 5e-5))
    spec = {0: (0.0192, 0.0239), 1: (0.0132, 0.0135), 2: (0.0117, 0.0120), 3: (0.0113, 0.0115), 4: (0.0116, 0.0114)}
    for j, (ml, mw) in spec.items():
        ref_rate(f"repetition d=7 {C.MODE_NAMES[j]} ML P_L against the spec table", *C.rate(t7, j), ml, 40000)
        ref_rate(f"repetition d=7 {C.MODE_NAMES[j]} MWPM P_L against the spec table", *C.rate(t7, nm + j), mw, 40000)
    spec_mi = [0.7231, 0.8017, 0.8186, 0.8227, 0.8240]
    check(g, "repetition readout MI at sigma=0.6 for b=0,1,2,3,cont", " ".join(f"{v:.4f}" for v in spec_mi),
          " ".join(f"{v:.4f}" for v in rp["mi"]), np.allclose(rp["mi"], spec_mi, atol=1e-4))

    sw = rp["sweep"]
    check(g, "MI-optimal 1-bit threshold at sigma=0.6", "t = 0.460 +- 0.001", f"{sw['t_mi']:.4f}",
          within(sw["t_mi"], 0.460, 1e-3))
    ml = C.tally_from_json(sw["ml"])
    tl = np.array(sw["t"])
    for t_ref, p_ref in [(0.15, 0.0159), (sw["t_mi"], 0.0125), (0.55, 0.0120), (0.90, 0.0137)]:
        j = int(np.argmin(np.abs(tl - t_ref)))
        ref_rate(f"1-bit sweep ML P_L at t={tl[j]:.3f} against the spec", *C.rate(ml, j), p_ref, 60000)
    both = C.tally_from_json(sw["mwpm"])          # columns: ML then MWPM, same 1e5 shots
    nt = len(tl)
    z = [C.diff(both, j, nt + j)[0] / C.diff(both, j, nt + j)[1] for j in range(nt)]
    check(g, "1-bit sweep: ML never worse than matching on the same shots",
          "P_ML - P_MWPM < 2 paired SE at every t", f"largest {max(z):.1f} SE", max(z) < 2)

    cl = C.load_json("classical.json")
    lim = cl["limits_db"]
    for name, ref in zip(C.MODE_NAMES, [1.77, 0.59, 0.29, 0.21, 0.19]):
        check(g, f"R=1/2 Shannon limit of the quantized BI-AWGN channel, {name}", f"{ref:.2f} dB +- 0.01",
              f"{lim[name]:.3f} dB", within(lim[name], ref, 0.01))
    check(g, "hard limit equals the closed-form BSC limit 1 - h(Q(sqrt(2 R Eb/N0))) = 1/2",
          f"{cl['bsc_limit_db']:.3f} dB, textbook about 1.8 dB", f"{lim['hard']:.3f} dB",
          within(lim["hard"], cl["bsc_limit_db"], 0.01) and within(cl["bsc_limit_db"], 1.77, 0.02))
    check(g, "continuous limit equals the BI-AWGN rate-1/2 limit", "0.187 dB +- 0.01",
          f"{lim['cont']:.3f} dB, closed form {cl['biawgn_limit_db']:.3f} dB",
          within(lim["cont"], 0.187, 0.01) and within(cl["biawgn_limit_db"], 0.187, 0.005))
    bl = cl["bler"]
    for name, eb, ref in [("cont", 2.25, 0.012), ("3 bits", 2.25, 0.015), ("2 bits", 2.25, 0.026),
                          ("1 bit", 2.25, 0.095), ("hard", 2.25, 0.90), ("hard", 3.75, 0.054)]:
        i = bl[name]["ebn0"].index(eb)
        r = bl[name]["k"][i] / bl[name]["n"][i]
        ref_rate(f"hw4 BP-100 BLER, {name} at {eb} dB, against the spec", r, np.sqrt(r * (1 - r) / bl[name]["n"][i]),
                 ref, 3000, unit="frames")
    sh = cl["share_db"]
    ratios = [sh[m]["se"] / sh[m]["se_independent"] for m in ("1 bit", "2 bits", "3 bits")]
    check(g, "hw4 dB share: joint-bootstrap SE does not exceed the independent-error formula",
          "joint SE / independent SE <= 1.10 for b = 1, 2, 3, bootstrap noise allowed",
          ", ".join(f"{m} {sh[m]['se']:.4f}/{sh[m]['se_independent']:.4f}" for m in ("1 bit", "2 bits", "3 bits")),
          max(ratios) <= 1.10)
    for h in cl["hw4_bp16"]:
        r, n = h["k"] / h["n"], h["n"]
        ref = h["hw4_errors"] / h["hw4_blocks"]
        ref_se = ref / np.sqrt(h["hw4_errors"])
        se = np.hypot(np.sqrt(r * (1 - r) / n), ref_se)
        check(g, f"BP-16 continuous at hw4 SNR {h['snr_db']} dB, Eb/N0 {h['ebn0_db']:.2f} dB, against hw4 results.csv",
              f"{ref:.4f} from {h['hw4_errors']} errors in {h['hw4_blocks']} blocks, within 2 combined SE",
              f"{r:.4f} ({h['k']}/{n}), {(r - ref) / se:+.1f} SE", abs(r - ref) <= 2 * se)


def main():
    invariants()
    references()
    n_fail = sum(not c["pass"] for c in CHECKS)
    C.save_json("checks.json", CHECKS)
    print(f"selfcheck: {len(CHECKS) - n_fail} PASS, {n_fail} FAIL")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
