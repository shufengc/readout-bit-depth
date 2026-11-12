"""Shared model, quantizer, codes and decoders for the readout bit depth feasibility test.

Readout model: a syndrome bit s is read as y = (1 - 2 s) + sigma * N(0, 1).
Noise model: phenomenological bit flips. Before each of T noisy syndrome rounds every data
qubit flips with probability p. A perfect final round reads the syndrome of the final data
state, and the logical observable is computed from that final data state. Every P_L is per
memory experiment.

Round convention, set by RBD_FINAL_FLIP. With 0, the default and the 2026-11-02 baseline, no flip
layer sits between the last noisy round and the final round, so the last noisy readout carries no
information: T flip layers, T - 1 informative noisy rounds. With 1, one more flip layer precedes the
final round, as the data readout error of a circuit-level memory does: T + 1 flip layers, T
informative noisy rounds. The baseline with T rounds equals this convention with T - 1 rounds.

RBD_OUT, RBD_RESULTS and RBD_WORKERS set the step output folder, the folder of results.json,
results.txt and figure.png, and the worker count. Their defaults are those of the baseline run.
"""
import json
import os
import sys
from collections import deque

import numpy as np
import pymatching
import scipy.sparse as sp
import ldpc.mod2 as m2
from scipy.optimize import minimize
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("RBD_OUT", os.path.join(HERE, "out"))
RESULTS = os.environ.get("RBD_RESULTS", HERE)
WORKERS = int(os.environ.get("RBD_WORKERS", "11"))
FINAL_FLIP = os.environ.get("RBD_FINAL_FLIP", "0") == "1"
MODES = [0, 1, 2, 3, "cont"]          # reliability bits b, then continuous readout
MODE_NAMES = ["hard", "1 bit", "2 bits", "3 bits", "cont"]


# ------------------------------------------------------------------ readout channel
def sigma_for_flip(p):
    """sigma with Q(1/sigma) = p, so the hard flip probability equals p: sigma = 1/Q^{-1}(p)."""
    return 1.0 / norm.isf(p)


def bin_probs(sigma, thr):
    """P(|y| in bin k, sign correct) and P(|y| in bin k, sign flipped) given the +1 input."""
    edges = np.concatenate([[0.0], np.sort(np.abs(np.asarray(thr, float))), [np.inf]])
    pc = norm.sf((edges[:-1] - 1) / sigma) - norm.sf((edges[1:] - 1) / sigma)
    pf = norm.cdf((-edges[:-1] - 1) / sigma) - norm.cdf((-edges[1:] - 1) / sigma)
    return pc, pf


def quantized_mi(sigma, thr):
    """Mutual information in bits of the binary-input channel with outputs (sign, |y| bin)."""
    pc, pf = bin_probs(sigma, thr)
    tot = pc + pf
    ok_c, ok_f = pc > 0, pf > 0
    return float(np.sum(pc[ok_c] * np.log2(2 * pc[ok_c] / tot[ok_c]))
                 + np.sum(pf[ok_f] * np.log2(2 * pf[ok_f] / tot[ok_f])))


_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(200)
_GH_W = _GH_W / _GH_W.sum()


def continuous_mi(sigma):
    """BI-AWGN mutual information E[1 - log2(1 + exp(-2y/sigma^2))], y ~ N(1, sigma^2)."""
    y = 1 + sigma * _GH_X
    return float(np.sum(_GH_W * (1 - np.logaddexp(0, -2 * y / sigma ** 2) / np.log(2))))


def bin_llr(sigma, thr):
    """Per-bin LLR log P(bin | correct) / P(bin | flipped)."""
    pc, pf = bin_probs(sigma, thr)
    return np.log(pc / pf)


def quantizer(sigma, bits):
    """MI-optimal thresholds on |y| for 2^bits bins per sign, the per-bin LLR table and the MI."""
    if bits == 0:
        thr = np.array([])
        return thr, bin_llr(sigma, thr), quantized_mi(sigma, thr)
    L = 2 ** bits
    starts = [np.linspace(0.3, 1.5, L - 1) * sigma,
              np.linspace(0.0, 1.0 + 2.5 * sigma, L + 1)[1:-1],
              np.quantile(np.abs(1 + sigma * np.random.default_rng(1).standard_normal(20000)),
                          np.arange(1, L) / L)]
    best = None
    for x0 in starts:
        r = minimize(lambda t: -quantized_mi(sigma, t), x0, method="Nelder-Mead",
                     options={"xatol": 1e-7, "fatol": 1e-13, "maxiter": 40000, "maxfev": 80000})
        if best is None or r.fun < best.fun:
            best = r
    thr = np.sort(np.abs(best.x))
    return thr, bin_llr(sigma, thr), quantized_mi(sigma, thr)


def readout_mi(sigma, mode):
    return continuous_mi(sigma) if mode == "cont" else quantizer(sigma, mode)[2]


def bhattacharyya(sigma, thr):
    """Bhattacharyya parameter Z = sum over outputs of sqrt(P(out | +1) P(out | -1)) of the channel
    with outputs (sign, |y| bin). A pairwise error over w independent readouts has probability at most
    Z^w, with the same exponent, so Z governs the logical error far below threshold."""
    pc, pf = bin_probs(sigma, thr)
    return float(2 * np.sum(np.sqrt(pc * pf)))


def continuous_bhattacharyya(sigma):
    """BI-AWGN Bhattacharyya parameter exp(-1/(2 sigma^2))."""
    return float(np.exp(-0.5 / sigma ** 2))


def quantizer_z(sigma, bits):
    """Thresholds on |y| that minimize the Bhattacharyya parameter for 2^bits bins per sign, the
    per-bin LLR table and the parameter."""
    if bits == 0:
        thr = np.array([])
        return thr, bin_llr(sigma, thr), bhattacharyya(sigma, thr)
    L = 2 ** bits
    t_mi = quantizer(sigma, bits)[0]
    starts = [t_mi, 1.3 * t_mi, np.linspace(0.0, 1.0 + 2.5 * sigma, L + 1)[1:-1]]
    best = None
    for x0 in starts:
        r = minimize(lambda t: np.log(bhattacharyya(sigma, t)), x0, method="Nelder-Mead",
                     options={"xatol": 1e-7, "fatol": 1e-14, "maxiter": 40000, "maxfev": 80000})
        if best is None or r.fun < best.fun:
            best = r
    thr = np.sort(np.abs(best.x))
    return thr, bin_llr(sigma, thr), bhattacharyya(sigma, thr)


def signed_llr(y, sigma, mode, table=None):
    """Signed LLR of each readout, positive means syndrome 0. table = (thr, llr) for quantized modes."""
    if mode == "cont":
        return 2 * y / sigma ** 2
    thr, wl = table
    return np.sign(y) * wl[np.searchsorted(thr, np.abs(y))]


# ------------------------------------------------------------------ uniform truncation baseline
UNIFORM_BITS = [1, 2, 3, 4, 5, 6, 7, 8]


def uniform_q(q, bits):
    """Uniform truncation of the soft flip probability q in [0, 1/2], after arXiv 2411.16228,
    App. G: q is rounded to the nearest multiple of 2^-bits. That paper
    does not say how a value of zero is handled; here it is held at 2^-(bits+2), the midpoint of the
    zero bin [0, 2^-(bits+1)), so every edge weight stays finite. Every other level is its bin midpoint."""
    step = 2.0 ** -bits
    qb = np.round(np.asarray(q, float) / step) * step
    return np.where(qb == 0, step / 4, qb)


def uniform_llr(y, sigma, bits):
    """Signed LLR log((1 - q_b)/q_b) from the uniformly truncated soft flip probability q_b.
    The decoder uses q_b as the flip probability, as in the cited paper."""
    q = np.exp(-np.logaddexp(0, np.abs(2 * y / sigma ** 2)))
    qb = uniform_q(q, bits)
    return np.sign(y) * np.log((1 - qb) / qb)


# ------------------------------------------------------------------ codes
def rep_check(d):
    h = np.zeros((d - 1, d), np.uint8)
    for i in range(d - 1):
        h[i, i] = h[i, i + 1] = 1
    return h


def planar_code(d):
    """Planar surface code as the hypergraph product of two length-d repetition codes.
    HZ detects X errors. lz is a Z logical: in ker(HX) and outside rowspace(HZ).
    lx is an X logical: in ker(HZ) and outside rowspace(HX)."""
    h = rep_check(d)
    Id, Im = np.eye(d, dtype=np.uint8), np.eye(d - 1, dtype=np.uint8)
    HZ = np.hstack([np.kron(h, Id), np.kron(Im, h.T)])
    HX = np.hstack([np.kron(Id, h), np.kron(h.T, Im)])

    def logical(Hker, Hrow):
        r0 = m2.rank(Hrow)
        ker = m2.nullspace(Hker).toarray().astype(np.uint8)
        return next(v for v in ker if m2.rank(np.vstack([Hrow, v])) > r0)

    return HX, HZ, logical(HX, HZ), logical(HZ, HX)


def repetition_memory_code(d):
    """Bit-flip repetition code: HZ = parity checks of neighbours, observable = data bit 0."""
    lz = np.zeros(d, np.uint8)
    lz[0] = 1
    return rep_check(d), lz


def graph_distance(H, logical):
    """Minimum weight of v with H v = 0 and logical . v = 1, for H whose columns have weight 1 or 2.
    Breadth-first search over (node, parity) states, with an extra boundary node."""
    H = np.asarray(H)
    m, n = H.shape
    B = m
    adj = [[] for _ in range(m + 1)]
    for j in range(n):
        rows = np.nonzero(H[:, j])[0]
        assert 1 <= len(rows) <= 2
        a, b = (rows[0], rows[1]) if len(rows) == 2 else (rows[0], B)
        adj[a].append((b, int(logical[j])))
        adj[b].append((a, int(logical[j])))
    best = np.inf
    for s in range(m + 1):
        dist = {(s, 0): 0}
        q = deque([(s, 0)])
        while q:
            u, par = q.popleft()
            if dist[(u, par)] >= best:
                break
            for v, l in adj[u]:
                st = (v, par ^ l)
                if st not in dist:
                    dist[st] = dist[(u, par)] + 1
                    q.append(st)
        if (s, 1) in dist:
            best = min(best, dist[(s, 1)])
    return int(best)


def flip_layers(T, final_flip=None):
    """Number of data flip layers: T, or T + 1 when a flip layer precedes the perfect final round."""
    return T + 1 if (FINAL_FLIP if final_flip is None else final_flip) else T


def spacetime(HZ, lz, T, final_flip=None):
    """Space-time check matrix for T noisy rounds plus one perfect final round.
    Detector (t, c) is meas[t, c] xor meas[t-1, c]. Columns: data flip of qubit i before round t
    (detector round t only), for every flip layer, then readout flip of check c in noisy round t
    (rounds t, t+1). With the final flip layer, round T is the perfect final round.
    F marks the columns that flip the observable lz . e_final."""
    mc, n = HZ.shape
    nl = flip_layers(T, final_flip)
    rows, cols = [], []
    r, c = np.nonzero(HZ)
    for t in range(nl):
        rows += list(t * mc + r)
        cols += list(t * n + c)
    off = nl * n
    for t in range(T):
        for k in range(mc):
            rows += [t * mc + k, (t + 1) * mc + k]
            cols += [off + t * mc + k] * 2
    H = sp.csc_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=((T + 1) * mc, nl * n + T * mc))
    F = sp.csc_matrix(np.concatenate([np.tile(lz, nl), np.zeros(T * mc, np.uint8)])[None, :])
    return H, F


# ------------------------------------------------------------------ sampling
def sample(rng, HZ, lz, T, p, sigma, shots, final_flip=None):
    """Phenomenological sampling with analog readout.
    Returns flips (shots, layers, n) with layers = flip_layers(T), analog y (shots, T, mc), perfect
    final syndrome (shots, mc), detectors (shots, (T+1) mc) and the true observable lz . e_final."""
    mc, n = HZ.shape
    flips = rng.random((shots, flip_layers(T, final_flip), n)) < p
    e = np.bitwise_xor.accumulate(flips, axis=1)
    s_true = (e.astype(np.float32) @ HZ.T.astype(np.float32)).astype(np.int64) % 2
    y = (1 - 2 * s_true[:, :T]) + sigma * rng.standard_normal((shots, T, mc))
    hard = (y < 0).astype(np.uint8)
    final = s_true[:, -1, :].astype(np.uint8)
    meas = np.concatenate([hard, final[:, None, :]], axis=1)
    det = meas.copy()
    det[:, 1:, :] ^= meas[:, :-1, :]
    truth = (e[:, -1, :].astype(np.int64) @ lz.astype(np.int64)) % 2
    return flips.astype(np.uint8), y, final, det.reshape(shots, -1), truth.astype(np.uint8)


# ------------------------------------------------------------------ matching
def matching_fixed(H, F, wdata, wmeas, T, n, mc):
    w = np.concatenate([np.full(H.shape[1] - T * mc, wdata), np.full(T * mc, wmeas)])
    return pymatching.Matching.from_check_matrix(H, weights=w, faults_matrix=F)


def matching_per_shot(H, F, wdata, abs_llr, det):
    """Rebuild the matching graph for every shot: data edges log((1-p)/p), measurement edges
    the per-shot bin LLR |L|. abs_llr has shape (shots, T*mc), ordered (t, c)."""
    nd = H.shape[1] - abs_llr.shape[1]
    wd = np.full(nd, wdata)
    out = np.zeros(det.shape[0], np.uint8)
    for k in range(det.shape[0]):
        w = np.concatenate([wd, np.maximum(abs_llr[k], 1e-6)])
        out[k] = pymatching.Matching.from_check_matrix(H, weights=w, faults_matrix=F).decode(det[k])[0]
    return out


# ------------------------------------------------------------------ exact ML on the repetition memory
def trellis_ml(d, p, llr, final_syn, chunk=4096, final_flip=None):
    """Exact ML for the repetition memory by the forward recursion over 2^d data states.
    llr: (shots, T, d-1) signed LLR of each noisy syndrome bit. final_syn: (shots, d-1) perfect
    final syndrome. Returns the log posterior odds that data bit 0 of the final state is 1.
    Each round applies d butterfly passes for the BSC(p) flips, then multiplies by
    exp(sum_c L_c/2 * (1 - 2 s_c(state))), which is the likelihood of the readouts up to a constant.
    With the final flip layer, one more set of butterfly passes precedes the final syndrome."""
    shots, T, _ = llr.shape
    ns = 2 ** d
    bits = (np.arange(ns)[:, None] >> np.arange(d)[None, :]) & 1
    pm = (1.0 - 2.0 * (bits[:, :-1] ^ bits[:, 1:])).T          # (d-1, 2^d)
    pow2 = 1 << np.arange(d)
    out = np.zeros(shots)
    for a in range(0, shots, chunk):
        b = min(shots, a + chunk)
        n = b - a
        alpha = np.zeros((n, ns))
        alpha[:, 0] = 1.0
        for t in range(T):
            for i in range(d):
                v = alpha.reshape(n, 2 ** (d - 1 - i), 2, 2 ** i)
                v[:] = (1 - p) * v + p * v[:, :, ::-1, :]
            ll = (0.5 * llr[a:b, t, :]) @ pm
            ll -= ll.max(axis=1, keepdims=True)
            alpha *= np.exp(ll)
            alpha /= alpha.sum(axis=1, keepdims=True)
        if flip_layers(T, final_flip) > T:
            for i in range(d):
                v = alpha.reshape(n, 2 ** (d - 1 - i), 2, 2 ** i)
                v[:] = (1 - p) * v + p * v[:, :, ::-1, :]
        c = np.zeros((n, d), np.int64)
        c[:, 1:] = np.cumsum(final_syn[a:b], axis=1) % 2       # state with bit 0 = 0
        i0 = c @ pow2
        i1 = (ns - 1) ^ i0
        r = np.arange(n)
        out[a:b] = np.log(np.maximum(alpha[r, i1], 1e-300)) - np.log(np.maximum(alpha[r, i0], 1e-300))
    return out


def brute_force_ml(d, T, p, llr, final_syn, final_flip=None):
    """Coset ML by enumerating all data flip patterns, 2^(layers d) with layers = flip_layers(T).
    Each readout flip probability is 1/(1+exp(|L|)) and its observed bit is L < 0. Returns the log
    posterior odds of bit 0 = 1."""
    nl = flip_layers(T, final_flip)
    nf = nl * d
    cfg = ((np.arange(2 ** nf)[:, None] >> np.arange(nf)[None, :]) & 1).astype(np.uint8)
    f = cfg.reshape(-1, nl, d)
    e = np.bitwise_xor.accumulate(f, axis=1)
    s = e[:, :, :-1] ^ e[:, :, 1:]                              # (cfg, layers, d-1)
    wf = cfg.sum(1)
    lp_data = wf * np.log(p) + (nf - wf) * np.log(1 - p)
    out = np.zeros(llr.shape[0])
    for k in range(llr.shape[0]):
        L = llr[k]
        obs = (L < 0).astype(np.uint8)
        log_q, log_1q = -np.logaddexp(0, np.abs(L)), -np.logaddexp(0, -np.abs(L))
        m = s[:, :T] ^ obs[None]
        lp = lp_data + np.where(m == 1, log_q[None], log_1q[None]).sum((1, 2))
        ok = np.all(s[:, -1, :] == final_syn[k][None], axis=1)
        cls = e[:, -1, 0]
        l1 = np.logaddexp.reduce(lp[ok & (cls == 1)])
        l0 = np.logaddexp.reduce(lp[ok & (cls == 0)])
        out[k] = l1 - l0
    return out


# ------------------------------------------------------------------ paired statistics
def tally(fails):
    """Sufficient statistics of a (shots, M) boolean failure matrix for paired comparisons."""
    f = np.asarray(fails, bool)
    return {"n": int(f.shape[0]), "k": f.sum(0).astype(np.int64),
            "x": (f[:, :, None] ^ f[:, None, :]).sum(0).astype(np.int64)}


def merge(tallies):
    t0 = tallies[0]
    return {"n": sum(t["n"] for t in tallies), "k": sum(t["k"] for t in tallies),
            "x": sum(t["x"] for t in tallies)}


def rate(t, i):
    r = t["k"][i] / t["n"]
    return float(r), float(np.sqrt(r * (1 - r) / t["n"]))


def diff(t, i, j):
    """Paired difference rate_i - rate_j and its standard error."""
    n = t["n"]
    dlt = (t["k"][i] - t["k"][j]) / n
    var = t["x"][i, j] / n - dlt ** 2
    return float(dlt), float(np.sqrt(max(var, 0.0) / n))


def second_moment(t, i, j):
    return (t["k"][i] + t["k"][j] - t["x"][i, j]) / (2 * t["n"])


def gap_fraction(t, ih, ib, isoft):
    """f = (P_hard - P_b)/(P_hard - P_cont) on paired shots, delta-method standard error."""
    n = t["n"]
    H, B, S = (t["k"][i] / n for i in (ih, ib, isoft))
    f = (H - B) / (H - S)
    coef = {ih: 1 - f, ib: -1.0, isoft: f}
    if ib == ih:
        coef = {ih: 0.0, isoft: 0.0}
    if ib == isoft:
        coef = {ih: 0.0, isoft: 0.0}
    var = sum(ci * cj * second_moment(t, i, j) for i, ci in coef.items() for j, cj in coef.items())
    return float(f), float(np.sqrt(max(var, 0.0) / n) / abs(H - S))


def gap_fraction_log(t, ih, ib, isoft):
    """g = (ln P_hard - ln P_b)/(ln P_hard - ln P_cont) on paired shots, delta-method standard error.
    The gradient c satisfies sum_i c_i P_i = 0, so Var = sum_ij c_i c_j P(fail i and fail j) / n."""
    n = t["n"]
    H, B, S = (t["k"][i] / n for i in (ih, ib, isoft))
    D = np.log(H) - np.log(S)
    g = (np.log(H) - np.log(B)) / D
    if ib in (ih, isoft):
        return float(g), 0.0
    coef = {ih: (1 - g) / (H * D), ib: -1.0 / (B * D), isoft: g / (S * D)}
    var = sum(ci * cj * second_moment(t, i, j) for i, ci in coef.items() for j, cj in coef.items())
    return float(g), float(np.sqrt(max(var, 0.0) / n))


def pattern_counts(fails):
    """Counts of each joint failure pattern over the M columns, index sum_j fail_j 2^j."""
    f = np.asarray(fails, bool)
    idx = f.astype(np.int64) @ (np.int64(1) << np.arange(f.shape[1], dtype=np.int64))
    return np.bincount(idx, minlength=1 << f.shape[1]).astype(np.int64)


def resample_k(pat, rng, boots, cols=None):
    """Joint bootstrap of per-column failure counts: multinomial resampling of the failure patterns,
    so columns decoded on the same shots keep their correlation. Returns (boots, len(cols))."""
    pat = np.asarray(pat, np.int64)
    m = int(round(np.log2(len(pat))))
    cols = list(range(m)) if cols is None else list(cols)
    bits = (np.arange(len(pat))[:, None] >> np.array(cols)[None, :]) & 1
    keep = pat > 0
    n = int(pat.sum())
    draws = rng.multinomial(n, pat[keep] / n, size=boots)
    return draws @ bits[keep]


def save_json(name, obj):
    """Write out/<name> through a hidden temporary file and an atomic rename."""
    os.makedirs(OUT, exist_ok=True)
    tmp = os.path.join(OUT, f".{name}.tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, os.path.join(OUT, name))


def restore_synced(path):
    """The Desktop sync client sometimes renames a freshly written file to '<stem> [conflicted N]<ext>'.
    If path is missing and such a copy exists, move the newest copy back to path."""
    if os.path.exists(path):
        return
    folder, base = os.path.split(path)
    stem, ext = os.path.splitext(base)
    copies = [os.path.join(folder, f) for f in os.listdir(folder)
              if f.startswith(stem + " [conflicted") and f.endswith(ext)]
    if copies:
        newest = max(copies, key=os.path.getmtime)
        os.replace(newest, path)
        print(f"restored {base} from {os.path.basename(newest)}, renamed by the sync client", file=sys.stderr)


def load_json(name):
    path = os.path.join(OUT, name)
    restore_synced(path)
    with open(path) as fh:
        return json.load(fh)


def tally_to_json(t):
    return {"n": t["n"], "k": t["k"].tolist(), "x": t["x"].tolist()}


def tally_from_json(j):
    return {"n": j["n"], "k": np.array(j["k"]), "x": np.array(j["x"])}
