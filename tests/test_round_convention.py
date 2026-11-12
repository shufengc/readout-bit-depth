"""Round convention of the phenomenological memory: the default without a flip layer before the
perfect final round, and RBD_FINAL_FLIP with one. Run with pytest from the repository root."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "feasibility", "readout-bit-depth"))
import common as C


def test_default_is_the_baseline_convention():
    assert C.flip_layers(5) == (6 if C.FINAL_FLIP else 5)
    assert C.flip_layers(5, final_flip=False) == 5
    assert C.flip_layers(5, final_flip=True) == 6


@pytest.mark.parametrize("final_flip", [False, True])
@pytest.mark.parametrize("label", ["surface d=5", "repetition d=7"])
def test_spacetime_reproduces_detectors_and_observable(label, final_flip):
    HZ, lz = C.planar_code(5)[1:3] if label.startswith("surface") else C.repetition_memory_code(7)
    T = 5 if label.startswith("surface") else 7
    mc, n = HZ.shape
    H, F = C.spacetime(HZ, lz, T, final_flip=final_flip)
    flips, y, final, det, truth = C.sample(np.random.default_rng([3, T]), HZ, lz, T, 0.05, 0.6, 2000,
                                           final_flip=final_flip)
    nl = T + 1 if final_flip else T
    assert flips.shape == (2000, nl, n) and y.shape == (2000, T, mc)
    e = np.bitwise_xor.accumulate(flips, axis=1)
    s_true = (e.astype(int) @ HZ.T.astype(int)) % 2
    meas_flip = (y < 0).astype(int) ^ s_true[:, :T]
    fault = np.concatenate([flips.reshape(2000, -1), meas_flip.reshape(2000, -1)], axis=1)
    assert H.shape == ((T + 1) * mc, nl * n + T * mc)
    assert np.array_equal((H @ fault.T % 2).T, det)
    assert np.array_equal((F @ fault.T % 2).ravel(), truth)
    assert np.array_equal(final, s_true[:, -1])


@pytest.mark.parametrize("d,T,readout", [(3, 3, "cont"), (3, 4, 2), (4, 2, "cont"), (3, 2, 0)])
def test_trellis_equals_brute_force_with_final_flip(d, T, readout):
    p, sigma = 0.1, 0.7
    HZ, lz = C.repetition_memory_code(d)
    _, y, final, _, _ = C.sample(np.random.default_rng([4, d, T]), HZ, lz, T, p, sigma, 150, final_flip=True)
    table = None if readout == "cont" else C.quantizer(sigma, readout)[:2]
    L = C.signed_llr(y, sigma, readout, table)
    a = C.trellis_ml(d, p, L, final, final_flip=True)
    b = C.brute_force_ml(d, T, p, L, final, final_flip=True)
    assert np.max(np.abs(a - b)) < 1e-9


def test_baseline_with_T_rounds_equals_final_flip_with_T_minus_1_rounds():
    """Without the final flip layer the last noisy readout carries no information, so dropping it and
    adding the flip layer leaves the posterior unchanged."""
    d, T, p, sigma = 5, 6, 0.06, 0.6
    HZ, lz = C.repetition_memory_code(d)
    _, y, final, _, _ = C.sample(np.random.default_rng(8), HZ, lz, T, p, sigma, 3000, final_flip=False)
    L = C.signed_llr(y, sigma, "cont")
    old = C.trellis_ml(d, p, L, final, final_flip=False)
    new = C.trellis_ml(d, p, L[:, :T - 1], final, final_flip=True)
    assert np.max(np.abs(old - new)) < 1e-9
    L2 = L.copy()
    L2[:, -1] = -L2[:, -1]
    assert np.max(np.abs(C.trellis_ml(d, p, L2, final, final_flip=False) - old)) < 1e-9


def test_last_noisy_round_is_informative_with_final_flip():
    d, T, p, sigma = 5, 5, 0.06, 0.6
    HZ, lz = C.repetition_memory_code(d)
    _, y, final, _, _ = C.sample(np.random.default_rng(9), HZ, lz, T, p, sigma, 3000, final_flip=True)
    L = C.signed_llr(y, sigma, "cont")
    a = C.trellis_ml(d, p, L, final, final_flip=True)
    L2 = L.copy()
    L2[:, -1] = -L2[:, -1]
    assert np.max(np.abs(C.trellis_ml(d, p, L2, final, final_flip=True) - a)) > 1.0


@pytest.mark.parametrize("final_flip", [False, True])
def test_matching_fixed_weights_cover_every_column(final_flip):
    HZ, lz = C.planar_code(3)[1:3]
    mc, n = HZ.shape
    T = 3
    H, F = C.spacetime(HZ, lz, T, final_flip=final_flip)
    M = C.matching_fixed(H, F, 3.0, 2.5, T, n, mc)
    assert M.num_fault_ids == 1
    w = sorted({round(e[2]["weight"], 9) for e in M.edges()})
    assert w == [2.5, 3.0]
