"""Batched belief-propagation decoders for binary LDPC codes.

Package D. Pure numpy; decodes a whole batch of frames at once and drops
frames from the active set as soon as their syndrome is zero.

    dec = LDPCDecoder(H)
    bits, iters, ok = dec.decode(llr, algo="spa", max_iter=50)

algo: "spa"  sum-product (exact BP, tanh rule in the phi domain)
      "ms"   min-sum
      "nms"  normalized min-sum, check messages scaled by alpha (default 0.75)
      "oms"  offset min-sum, check magnitudes reduced by beta (default 0.15)

LLR convention: positive means bit 0.
"""
import numpy as np


def _phi(x):
    x = np.clip(x, 1e-12, 50.0)
    return np.log1p(2.0 / np.expm1(x))  # = -log(tanh(x/2))


class LDPCDecoder:
    def __init__(self, H):
        H = np.asarray(H, dtype=np.uint8)
        self.H = H
        m, n = H.shape
        self.m, self.n = m, n
        rows, cols = np.nonzero(H)  # sorted by row -> edges grouped by check
        self.E = len(rows)
        self.edge_var = cols
        self.edge_chk = rows
        dc = np.bincount(rows, minlength=m)
        dv = np.bincount(cols, minlength=n)
        if not (np.all(dc == dc[0]) and np.all(dv == dv[0])):
            raise ValueError("this fast decoder assumes a regular H")
        self.dc, self.dv = int(dc[0]), int(dv[0])
        self.chk_edges = np.arange(self.E).reshape(m, self.dc)
        order = np.argsort(cols, kind="stable")
        self.var_edges = order.reshape(n, self.dv)
        self.chk_vars = cols.reshape(m, self.dc)

    def syndrome(self, bits):
        return bits[:, self.chk_vars].sum(axis=2) & 1

    def _check_update(self, v2c, algo, alpha, beta):
        X = v2c[:, self.chk_edges]  # (B, m, dc)
        neg = X < 0
        parity = np.logical_xor.reduce(neg, axis=2)
        sgn_excl = np.where(neg ^ parity[..., None], -1.0, 1.0)
        A = np.abs(X)
        if algo == "spa":
            P = _phi(A)
            mag = _phi(P.sum(axis=2, keepdims=True) - P)
        else:
            i1 = np.argmin(A, axis=2)
            m1 = np.take_along_axis(A, i1[..., None], axis=2)
            A2 = A.copy()
            np.put_along_axis(A2, i1[..., None], np.inf, axis=2)
            m2 = A2.min(axis=2, keepdims=True)
            is_min = np.arange(self.dc)[None, None, :] == i1[..., None]
            mag = np.where(is_min, m2, m1)
            if algo == "nms":
                mag = alpha * mag
            elif algo == "oms":
                mag = np.maximum(mag - beta, 0.0)
        c2v = np.empty_like(v2c)
        c2v[:, self.chk_edges] = sgn_excl * mag
        return c2v

    def decode(self, llr, algo="spa", max_iter=50, alpha=0.75, beta=0.15):
        llr = np.asarray(llr, dtype=np.float64)
        B = llr.shape[0]
        out_bits = (llr < 0).astype(np.uint8)
        out_iter = np.full(B, max_iter, dtype=np.int32)
        ok = np.zeros(B, dtype=bool)

        # frames already valid at iteration 0
        s0 = self.syndrome(out_bits).any(axis=1)
        ok[~s0] = True
        out_iter[~s0] = 0
        active = np.flatnonzero(s0)
        if active.size == 0:
            return out_bits, out_iter, ok

        L = llr[active]
        v2c = L[:, self.edge_var]
        for it in range(1, max_iter + 1):
            c2v = self._check_update(v2c, algo, alpha, beta)
            total = L + c2v[:, self.var_edges].sum(axis=2)
            bits = (total < 0).astype(np.uint8)
            done = ~self.syndrome(bits).any(axis=1)
            out_bits[active] = bits
            if done.any():
                idx = active[done]
                ok[idx] = True
                out_iter[idx] = it
                keep = ~done
                active = active[keep]
                if active.size == 0:
                    break
                L = L[keep]
                total = total[keep]
                c2v = c2v[keep]
            v2c = total[:, self.edge_var] - c2v
        return out_bits, out_iter, ok
