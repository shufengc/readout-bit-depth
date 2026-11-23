"""(3,6)-regular LDPC code construction, encoder and graph utilities.

Package D (classical LDPC counterpart). The HW4 matrix of the repository,
feasibility/readout-bit-depth/parity-check.csv, loads with load_H.
"""
from collections import deque
import numpy as np


# ----------------------------------------------------------------------------
# Construction: progressive edge growth (Hu, Eleftheriou, Arnold 2005)
# ----------------------------------------------------------------------------
def peg_regular(n=600, dv=3, dc=6, seed=0):
    """Build an n-column (dv,dc)-regular parity-check matrix with PEG.

    Each new edge of a variable node goes to a check node at maximum depth
    in the current Tanner graph (or one not yet reachable), breaking ties by
    the lowest current check degree, then at random. Check degree is capped
    at dc so the result is exactly regular.
    """
    rng = np.random.default_rng(seed)
    m = n * dv // dc
    var_nb = [[] for _ in range(n)]
    chk_nb = [[] for _ in range(m)]
    chk_deg = np.zeros(m, dtype=int)

    for v in range(n):
        for k in range(dv):
            open_chk = np.flatnonzero(chk_deg < dc)
            if k == 0:
                cand = open_chk
            else:
                # BFS from v over the current graph; record check depths
                depth_c = np.full(m, -1)
                seen_v = {v}
                frontier = [v]
                d = 0
                last_reach = None
                while frontier:
                    new_c = []
                    for u in frontier:
                        for c in var_nb[u]:
                            if depth_c[c] < 0:
                                depth_c[c] = d
                                new_c.append(c)
                    reached = depth_c >= 0
                    unreached_open = open_chk[~reached[open_chk]]
                    if unreached_open.size > 0:
                        last_reach = unreached_open
                    else:
                        # all open checks reached: take those at max depth
                        break
                    nxt = []
                    for c in new_c:
                        for u in chk_nb[c]:
                            if u not in seen_v:
                                seen_v.add(u)
                                nxt.append(u)
                    frontier = nxt
                    d += 1
                    if not new_c:
                        break
                if last_reach is not None and (depth_c[open_chk] < 0).any():
                    cand = open_chk[depth_c[open_chk] < 0]
                else:
                    dmax = depth_c[open_chk].max()
                    cand = open_chk[depth_c[open_chk] == dmax]
                cand = np.array([c for c in cand if c not in var_nb[v]])
                if cand.size == 0:
                    cand = np.array([c for c in open_chk if c not in var_nb[v]])
            mindeg = chk_deg[cand].min()
            cand = cand[chk_deg[cand] == mindeg]
            c = int(rng.choice(cand))
            var_nb[v].append(c)
            chk_nb[c].append(v)
            chk_deg[c] += 1

    H = np.zeros((m, n), dtype=np.uint8)
    for v in range(n):
        for c in var_nb[v]:
            H[c, v] = 1
    return H


def load_H(path):
    """Load a parity-check matrix from .npy, .txt/.csv (dense 0/1) or alist."""
    if path.endswith(".npy"):
        return np.load(path).astype(np.uint8)
    if path.endswith(".alist"):
        with open(path) as f:
            tok = f.read().split()
        it = iter(tok)
        n, m = int(next(it)), int(next(it))
        next(it); next(it)
        col_w = [int(next(it)) for _ in range(n)]
        [int(next(it)) for _ in range(m)]
        H = np.zeros((m, n), dtype=np.uint8)
        maxw = max(col_w)
        for v in range(n):
            for j in range(maxw):
                c = int(next(it))
                if c > 0:
                    H[c - 1, v] = 1
        return H
    A = np.loadtxt(path, delimiter="," if path.endswith(".csv") else None).astype(int)
    if A.max() > 1:
        # HW4 / team format: one row per check, entries are 0-based column indices
        m = A.shape[0]
        n = int(A.max()) + 1
        H = np.zeros((m, n), dtype=np.uint8)
        H[np.repeat(np.arange(m), A.shape[1]), A.ravel()] = 1
        return H
    return A.astype(np.uint8)


# ----------------------------------------------------------------------------
# GF(2) linear algebra
# ----------------------------------------------------------------------------
def gf2_rref(A):
    A = A.copy().astype(np.uint8)
    m, n = A.shape
    pivots = []
    r = 0
    for c in range(n):
        if r == m:
            break
        rows = np.flatnonzero(A[r:, c]) + r
        if rows.size == 0:
            continue
        p = rows[0]
        if p != r:
            A[[r, p]] = A[[p, r]]
        others = np.flatnonzero(A[:, c])
        others = others[others != r]
        A[others] ^= A[r]
        pivots.append(c)
        r += 1
    return A[:r], pivots


def gf2_rank(A):
    return len(gf2_rref(A)[1])


def generator_matrix(H):
    """Systematic-form generator G (k x n) with H G^T = 0 over GF(2)."""
    R, piv = gf2_rref(H)
    n = H.shape[1]
    free = [c for c in range(n) if c not in set(piv)]
    k = len(free)
    G = np.zeros((k, n), dtype=np.uint8)
    for i, f in enumerate(free):
        G[i, f] = 1
        # pivot variable p_j = sum over free f of R[j, f]
        G[i, piv] = R[:, f]
    assert not ((H.astype(int) @ G.T.astype(int)) % 2).any()
    return G


def encode(G, msgs):
    return (msgs.astype(np.int64) @ G.astype(np.int64)) % 2


# ----------------------------------------------------------------------------
# Graph statistics
# ----------------------------------------------------------------------------
def girth(H):
    """Shortest cycle length of the Tanner graph (BFS from every variable)."""
    m, n = H.shape
    var_nb = [np.flatnonzero(H[:, v]) for v in range(n)]
    chk_nb = [np.flatnonzero(H[c]) for c in range(m)]
    best = np.inf
    for s in range(n):
        # nodes: variables 0..n-1, checks n..n+m-1
        dist = {s: 0}
        parent = {s: -1}
        q = deque([s])
        while q:
            u = q.popleft()
            if 2 * dist[u] >= best:
                break
            nbrs = (var_nb[u] + n) if u < n else chk_nb[u - n]
            for w in nbrs:
                w = int(w)
                if w not in dist:
                    dist[w] = dist[u] + 1
                    parent[w] = u
                    q.append(w)
                elif parent[u] != w:
                    best = min(best, dist[u] + dist[w] + 1)
    return int(best)
