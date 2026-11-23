"""Checks for package D: the HW4 code, the BI-AWGN channel and quantizers,
the BP decoders, and agreement with member A's readout tables."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "feasibility" / "readout-bit-depth"))
sys.path.insert(0, str(ROOT / "experiments"))
from classical_ldpc import channel as ch
from classical_ldpc import codes as lc
from classical_ldpc import readout_a
from classical_ldpc import sim
from classical_ldpc.decoders import LDPCDecoder

H_PATH = ROOT / "feasibility" / "readout-bit-depth" / "parity-check.csv"


@pytest.fixture(scope="module")
def H():
    return lc.load_H(str(H_PATH))


@pytest.fixture(scope="module")
def G(H):
    return lc.generator_matrix(H)


@pytest.fixture(scope="module")
def dec(H):
    return LDPCDecoder(H)


def test_hw4_code_structure(H):
    assert H.shape == (300, 600)
    assert (H.sum(0) == 3).all() and (H.sum(1) == 6).all()
    assert lc.gf2_rank(H) == 300
    assert lc.girth(H) >= 6


def test_codewords_satisfy_parity(H, G):
    rng = np.random.default_rng(1)
    cw = lc.encode(G, rng.integers(0, 2, (200, G.shape[0])))
    assert not ((cw @ H.T.astype(int)) % 2).any()


def test_shannon_limits_rate_half():
    assert ch.shannon_limit_db(0.5) == pytest.approx(0.187, abs=0.005)
    assert ch.shannon_limit_db(0.5, 1) == pytest.approx(1.772, abs=0.005)


def test_bsc_capacity_formula():
    s = ch.sigma_from_ebn0(2.0, 0.5)
    p = ch.ndtr(-1 / s)
    assert ch.quantized_capacity(s, 1) == pytest.approx(1 + p * np.log2(p) + (1 - p) * np.log2(1 - p), abs=1e-12)


def test_mi_grows_with_bits_and_stays_below_capacity():
    s = ch.sigma_from_ebn0(2.0, 0.5)
    mis = [ch.quantized_capacity(s, b, "mi_opt") for b in (1, 2, 3, 4)]
    assert all(np.diff(mis) > 0) and mis[-1] < ch.biawgn_capacity(s)
    for b in (2, 3, 4):
        assert mis[b - 1] >= ch.quantized_capacity(s, b, "uniform_y") - 1e-9
        assert mis[b - 1] >= ch.quantized_capacity(s, b, "uniform_p") - 1e-9


def test_bin_probabilities_match_sampling():
    s = ch.sigma_from_ebn0(2.0, 0.5)
    q = ch.design_quantizer(s, 3, "mi_opt")
    assert len(q.llr) == 8 and np.allclose(q.llr, -q.llr[::-1]) and np.all(np.diff(q.llr) > 0)
    y = np.random.default_rng(2).normal(1, s, 400000)
    emp = np.bincount(q.bin_index(y), minlength=8) / y.size
    pp, _ = ch._bin_probs(q.edges, s)
    assert np.abs(emp - pp).max() < 3e-3


@pytest.mark.parametrize("ebn0", [1.5, 2.5, 3.5])
@pytest.mark.parametrize("stored", [2, 3, 4])
@pytest.mark.parametrize("method", ["mi_opt", "uniform_y"])
def test_independent_quantizer_agrees_with_member_a(ebn0, stored, method):
    """D's own MI-optimal and equal-step quantizers reproduce A's mi{b} and us{b}."""
    s = ch.sigma_from_ebn0(ebn0, 0.5)
    mine = ch.design_quantizer(s, stored, method)
    theirs = readout_a.design_quantizer(s, stored, method)
    np.testing.assert_allclose(mine.pos, theirs.pos, atol=1e-5)
    assert mine.mutual_info() == pytest.approx(theirs.mutual_info(), abs=1e-8)
    y = np.random.default_rng(0).normal(1, s, 20000)
    np.testing.assert_allclose(mine.quantize(y), theirs.quantize(y), atol=5e-5)


def test_noiseless_codewords_need_no_iterations(G, dec):
    cw = lc.encode(G, np.random.default_rng(3).integers(0, 2, (50, G.shape[0])))
    _, it, ok = dec.decode(10.0 * (1 - 2.0 * cw))
    assert ok.all() and (it == 0).all()


@pytest.mark.parametrize("algo", ["spa", "ms", "nms", "oms"])
def test_single_flip_is_corrected(G, dec, algo):
    cw = lc.encode(G, np.random.default_rng(4).integers(0, 2, (20, G.shape[0]))).astype(np.uint8)
    llr = 4.0 * (1 - 2.0 * cw)
    llr[:, 5] *= -1
    bits, _, ok = dec.decode(llr, algo)
    np.testing.assert_array_equal(bits, cw)
    assert ok.all()


def test_all_zero_codeword_is_representative(G, dec):
    """Output symmetry: BLER of the all-zero word equals that of random words."""
    sig = ch.sigma_from_ebn0(2.0, 0.5)
    r = np.random.default_rng(5)
    q = ch.design_quantizer(sig, 3, "mi_opt")
    c = lc.encode(G, r.integers(0, 2, (2000, G.shape[0]))).astype(np.uint8)
    b1, _, _ = dec.decode(q.quantize(ch.transmit(c, sig, r)), "spa")
    f_rand = (b1 != c).any(1).mean()
    b0, _, _ = dec.decode(q.quantize(1 + sig * r.standard_normal((2000, 600))), "spa")
    f_zero = b0.any(1).mean()
    se = np.sqrt(f_rand * (1 - f_rand) / 2000 + f_zero * (1 - f_zero) / 2000)
    assert abs(f_rand - f_zero) < 3.5 * se


def test_min_sum_is_scale_invariant(dec):
    sig = ch.sigma_from_ebn0(2.0, 0.5)
    y = 1 + sig * np.random.default_rng(6).standard_normal((300, 600))
    L = 2 * y / sig ** 2
    a, _, _ = dec.decode(L, "ms")
    b, _, _ = dec.decode(3.7 * L, "ms")
    np.testing.assert_array_equal(a, b)


def test_crossing_estimate_on_exact_grid_point():
    mid, _, _ = sim.ebn0_at_bler([1, 2, 3], [1e-1, 1e-2 * 0.999999, 1e-3], [1e6] * 3)
    assert mid == pytest.approx(2.0, abs=1e-3)
