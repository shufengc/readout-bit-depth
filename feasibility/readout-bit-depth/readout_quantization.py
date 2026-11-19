"""Shared Gaussian readout tables for the equal-storage comparison in milestone 2."""

from dataclasses import dataclass
from functools import cache
import re

import numpy as np
from scipy.optimize import minimize_scalar

import common as C


@dataclass(frozen=True)
class Readout:
    """A quantizer and its decoder weights for a fixed readout noise level."""

    name: str
    sigma: float
    bits: int | None
    thresholds: tuple[float, ...]
    weights: tuple[float, ...]
    mi: float
    unit_scale_rate: float
    q_intervals: int | None = None
    delta: float | None = None

    @property
    def stored_bits(self):
        return None if self.bits is None else self.bits + 1

    @property
    def levels(self):
        return None if self.bits is None else len(self.weights)

    def bin_index(self, y):
        """Return magnitude codes in order from lowest to highest confidence."""
        if self.bits is None:
            raise ValueError("Continuous readout has no bin index")
        y = np.asarray(y)
        if self.q_intervals is not None:
            q = np.exp(-np.logaddexp(0, np.abs(2 * y / self.sigma**2)))
            # Keep the existing NumPy nearest-even reference rounding at exact ties.
            q_index = np.rint(q / 0.5 * self.q_intervals).astype(np.intp)
            return self.q_intervals - q_index
        return np.searchsorted(self.thresholds, np.abs(y))

    def signed_llr(self, y):
        y = np.asarray(y)
        if self.bits is None:
            return C.signed_llr(y, self.sigma, "cont")
        return np.sign(y) * np.asarray(self.weights)[self.bin_index(y)]


def _uniform_delta(sigma, bits):
    indices = np.arange(1, 2**bits)

    def objective(delta):
        return -C.quantized_mi(sigma, indices * delta)

    grid = np.linspace(1e-3, 3 / len(indices) + 0.5, 3000)
    i = np.argmin([objective(delta) for delta in grid])
    bounds = (grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)])
    result = minimize_scalar(objective, bounds=bounds, method="bounded", options={"xatol": 1e-10})
    return float(min((result.x, grid[i]), key=objective))


@cache
def build_readout(sigma, name):
    """Build hard, cont, mi/us (1–4 bits), or pc/pz/pg/ur/uc (1–8 bits).

    pc, pz and pg share the full probability grid. ur and uc share the legacy
    grid. Within a grid, only the decoder weights change.
    """
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    if name == "cont":
        mi = C.continuous_mi(sigma)
        return Readout(name, sigma, None, (), (), mi, mi)

    delta = q_intervals = weights = None
    if name == "hard":
        bits, thresholds = 0, np.array([])
    else:
        match = re.fullmatch(r"(mi|us|pc|pz|pg|ur|uc)([1-8])", name)
        if match is None:
            raise ValueError(f"Unknown readout arm {name!r}")
        family, bit_text = match.groups()
        bits = int(bit_text)
        if family in ("mi", "us") and bits > 4:
            raise ValueError(f"{family} supports up to four reliability bits")

        if family == "mi":
            thresholds = C.quantizer(sigma, bits)[0]
        elif family == "us":
            delta = build_readout(sigma, "mi1").thresholds[0] if bits == 1 else _uniform_delta(sigma, bits)
            thresholds = delta * np.arange(1, 2**bits)
        else:
            q_intervals = 2**(bits - 1) if family in ("ur", "uc") else 2**bits - 1
            step = 0.5 / q_intervals
            q_edges = (np.arange(q_intervals) + 0.5) * step
            thresholds = (sigma**2 / 2 * np.log((1 - q_edges) / q_edges))[::-1]
            if family in ("ur", "pz", "pg"):
                levels = np.arange(q_intervals, -1, -1) / q_intervals * 0.5
                levels[-1] = np.finfo(float).eps if family == "pg" else step / 4
                weights = np.log((1 - levels) / levels)

    correct, flipped = C.bin_probs(sigma, thresholds)
    if weights is None:
        weights = C.bin_llr(sigma, thresholds)
    if not np.all(np.isfinite(weights)) or not np.all(np.diff(thresholds) > 0):
        raise ValueError(f"{name} at sigma={sigma} has an invalid or numerically unresolved bin")
    mi = C.quantized_mi(sigma, thresholds)
    rate = 1 - (correct @ np.logaddexp(0, -weights) + flipped @ np.logaddexp(0, weights)) / np.log(2)
    return Readout(name, sigma, bits, tuple(thresholds), tuple(weights), mi, float(rate), q_intervals, delta)
