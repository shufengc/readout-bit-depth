"""BPSK over AWGN, readout quantizers, mutual information and Shannon limits.

Package D. The quantizers here are an independent re-implementation used to
cross-check member A's readout_quantization.py (agreement to about 1e-6 in
thresholds and weights). Experiments use A's tables through readout_a.py,
except where they need LLR variants that A's module does not provide.
Interface:

    q = design_quantizer(sigma, n_bits, method)   # n_bits = TOTAL bits incl. sign
    q.edges    # full bin edges, length 2**n_bits + 1, symmetric around 0
    q.llr      # exact LLR log P(bin|bit 0) / P(bin|bit 1) per bin
    q.quantize(y) -> LLR array

readout_a.design_quantizer has the same signature.

Conventions
-----------
bit 0 -> x = +1, bit 1 -> x = -1, y = x + sigma * z.
sigma^2 = 1 / (2 R Eb/N0). Channel LLR of continuous y is 2 y / sigma^2.
"""
import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import ndtr  # standard normal CDF

LOG2 = np.log(2.0)


# ----------------------------------------------------------------------------
# Channel
# ----------------------------------------------------------------------------
def sigma_from_ebn0(ebn0_db, rate):
    return np.sqrt(1.0 / (2.0 * rate * 10 ** (ebn0_db / 10.0)))


def ebn0_from_sigma(sigma, rate):
    return 10 * np.log10(1.0 / (2.0 * rate * sigma ** 2))


def transmit(codewords, sigma, rng):
    """BPSK-modulate 0/1 codewords and add Gaussian noise."""
    x = 1.0 - 2.0 * codewords
    return x + sigma * rng.standard_normal(x.shape)


# ----------------------------------------------------------------------------
# Quantizers
# ----------------------------------------------------------------------------
def _bin_probs(edges, sigma):
    """P(bin | x=+1) and P(bin | x=-1) for the given full edge vector."""
    cdf_p = ndtr((edges - 1.0) / sigma)
    cdf_m = ndtr((edges + 1.0) / sigma)
    pp = np.diff(cdf_p)
    pm = np.diff(cdf_m)
    return np.clip(pp, 1e-300, None), np.clip(pm, 1e-300, None)


def mutual_info_bins(edges, sigma):
    """I(X;Q(Y)) in bits for uniform binary input."""
    pp, pm = _bin_probs(edges, sigma)
    tot = pp + pm
    return 0.5 * np.sum(pp * np.log2(2 * pp / tot) + pm * np.log2(2 * pm / tot))


def _full_edges(pos):
    pos = np.sort(np.asarray(pos, dtype=float))
    return np.concatenate([[-np.inf], -pos[::-1], [0.0], pos, [np.inf]])


class Quantizer:
    """Symmetric threshold quantizer on y with a per-bin LLR table."""

    def __init__(self, pos_thresholds, sigma, method, n_bits, llr_mode="exact"):
        self.method = method
        self.n_bits = n_bits
        self.sigma = sigma
        self.pos = np.sort(np.asarray(pos_thresholds, dtype=float))
        self.edges = _full_edges(self.pos)
        pp, pm = _bin_probs(self.edges, sigma)
        self.llr_exact = np.log(pp / pm)
        self.llr = self.llr_exact.copy()
        self.set_llr_mode(llr_mode)

    # -- LLR calibration variants ------------------------------------------
    def set_llr_mode(self, mode, sigma_assumed=None):
        """Choose how each bin is turned into a decoder input.

        exact     : exact bin LLR under the true sigma (default, the reference)
        midpoint  : 2*y_mid/sigma^2, i.e. reconstruct y at the bin centre and
                    use the continuous-channel formula. The open outer bin uses
                    t_K + (t_K - t_{K-1})/2 (or 2*t_1 when only one threshold).
        mismatch  : exact bin LLR but computed for a wrong sigma_assumed
        """
        self.llr_mode = mode
        if mode == "exact":
            self.llr = self.llr_exact.copy()
        elif mode == "midpoint":
            e = self.edges.copy()
            pos = self.pos
            if pos.size == 0:
                outer = 1.0
            elif pos.size == 1:
                outer = 2 * pos[0]
            else:
                outer = pos[-1] + (pos[-1] - pos[-2]) / 2
            mids = np.empty(len(e) - 1)
            for i in range(len(e) - 1):
                lo, hi = e[i], e[i + 1]
                if np.isinf(lo):
                    mids[i] = -outer
                elif np.isinf(hi):
                    mids[i] = outer
                else:
                    mids[i] = 0.5 * (lo + hi)
            self.llr = 2 * mids / self.sigma ** 2
        elif mode == "mismatch":
            pp, pm = _bin_probs(self.edges, sigma_assumed)
            self.llr = np.log(pp / pm)
        else:
            raise ValueError(mode)
        return self

    def bin_index(self, y):
        return np.searchsorted(self.edges, y, side="right") - 1

    def quantize(self, y):
        return self.llr[self.bin_index(y)]

    def mutual_info(self):
        return mutual_info_bins(self.edges, self.sigma)


class Continuous:
    """Unquantized readout: LLR = 2y/sigma^2."""

    method = "continuous"
    n_bits = np.inf

    def __init__(self, sigma):
        self.sigma = sigma

    def quantize(self, y):
        return 2.0 * y / self.sigma ** 2

    def mutual_info(self):
        return biawgn_capacity(self.sigma)


def _opt_mi_thresholds(sigma, K):
    """Positive thresholds t_1<...<t_K maximizing I(X;Q(Y))."""
    if K == 0:
        return np.array([])

    def neg_mi(theta):
        pos = np.cumsum(np.exp(theta))
        return -mutual_info_bins(_full_edges(pos), sigma)

    best = None
    for span in (1.0, 2.0, 3.0):
        step = span * sigma / (K + 1) + 0.05
        theta0 = np.log(np.full(K, step))
        r = minimize(neg_mi, theta0, method="Nelder-Mead",
                     options=dict(xatol=1e-7, fatol=1e-12, maxiter=20000))
        if best is None or r.fun < best.fun:
            best = r
    return np.cumsum(np.exp(best.x))


def _uniform_y_thresholds(sigma, K):
    """Uniform ADC on y; step chosen to maximize MI (a fair, tuned ADC)."""
    if K == 0:
        return np.array([])
    j = np.arange(1, K + 1)

    def neg_mi(log_step):
        return -mutual_info_bins(_full_edges(j * np.exp(log_step)), sigma)

    r = minimize_scalar(neg_mi, bounds=(np.log(1e-3), np.log(10.0)), method="bounded")
    return j * np.exp(r.x)


def _uniform_p_thresholds(sigma, K):
    """Uniform rounding of the soft flip probability q = 1/(1+e^|L|) in [0, 1/2]
    to 2^(b-1) levels (the baseline of arXiv 2411.16228). Bin edges in q map to
    thresholds on |y| through |L| = log((1-q)/q) and |y| = sigma^2 |L| / 2.
    """
    if K == 0:
        return np.array([])
    levels = K + 1
    q_edges = 0.5 * np.arange(1, levels) / levels  # interior edges in q
    absL = np.log((1 - q_edges) / q_edges)
    return np.sort(sigma ** 2 * absL / 2.0)


METHODS = {
    "mi_opt": _opt_mi_thresholds,
    "uniform_y": _uniform_y_thresholds,
    "uniform_p": _uniform_p_thresholds,
}


def design_quantizer(sigma, n_bits, method="mi_opt"):
    """n_bits = TOTAL bits per readout including the sign bit.

    n_bits=1 is the hard decision for every method. n_bits=None or np.inf
    returns the continuous (unquantized) channel.
    """
    if n_bits is None or n_bits == np.inf:
        return Continuous(sigma)
    K = 2 ** (n_bits - 1) - 1
    if n_bits == 1:
        return Quantizer([], sigma, "hard", 1)
    return Quantizer(METHODS[method](sigma, K), sigma, method, n_bits)


# ----------------------------------------------------------------------------
# Capacities and Shannon limits
# ----------------------------------------------------------------------------
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(200)
_GH_W = _GH_W / _GH_W.sum()


def biawgn_capacity(sigma):
    """Capacity of the unquantized BI-AWGN channel in bits."""
    L = 2 / sigma ** 2 + (2 / sigma) * _GH_X  # LLR given x=+1
    return 1.0 - np.sum(_GH_W * np.logaddexp(0, -L)) / LOG2


def quantized_capacity(sigma, n_bits, method="mi_opt"):
    return design_quantizer(sigma, n_bits, method).mutual_info()


def shannon_limit_db(rate, n_bits=None, method="mi_opt"):
    """Smallest Eb/N0 (dB) at which the (quantized) channel capacity equals rate.
    The quantizer is re-designed at every sigma (matched design)."""
    f = lambda e: quantized_capacity(sigma_from_ebn0(e, rate), n_bits, method) - rate
    return brentq(f, -3.0, 10.0, xtol=1e-6)
