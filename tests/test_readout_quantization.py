"""Check equal storage, shared partitions and Gaussian readout calibration."""

from dataclasses import replace
from multiprocessing import Pool
import os
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "feasibility" / "readout-bit-depth"))
sys.path.insert(0, str(ROOT / "experiments"))
import common as C
from calibrated_readout import decode_chunk
from readout_quantization import _uniform_delta, build_readout


SIGMA = C.sigma_for_flip(0.03)


def test_hard_and_continuous_reference():
    hard = build_readout(SIGMA, "hard")
    continuous = build_readout(SIGMA, "cont")
    assert hard.stored_bits == hard.levels == 1
    assert hard.weights == pytest.approx((np.log(0.97 / 0.03),))
    y = np.array([-1, -0.01, 0, 0.01, 1])
    np.testing.assert_array_equal(continuous.signed_llr(y), 2 * y / SIGMA**2)


@pytest.mark.parametrize("bits", range(1, 9))
def test_probability_grids_share_bins_and_match_reference(bits):
    y = np.random.default_rng(32).normal(size=100_000)
    ur, uc, pc, pz, pg = (build_readout(SIGMA, f"{family}{bits}") for family in ("ur", "uc", "pc", "pz", "pg"))
    assert all(arm.stored_bits == bits + 1 for arm in (ur, uc, pc, pz, pg))
    assert ur.levels == uc.levels == 2**(bits - 1) + 1
    assert pc.levels == pz.levels == pg.levels == 2**bits
    assert pc.thresholds == pz.thresholds == pg.thresholds
    assert ur.thresholds == uc.thresholds
    np.testing.assert_array_equal(ur.bin_index(y), uc.bin_index(y))
    np.testing.assert_array_equal(pc.bin_index(y), pz.bin_index(y))
    np.testing.assert_array_equal(pc.bin_index(y), pg.bin_index(y))
    np.testing.assert_array_equal(ur.signed_llr(y), C.uniform_llr(y, SIGMA, bits))

    q = np.exp(-np.logaddexp(0, np.abs(2 * y / SIGMA**2)))
    intervals = 2**bits - 1
    rounded = np.round(q / 0.5 * intervals) / intervals * 0.5
    rounded = np.where(rounded == 0, np.finfo(float).eps, rounded)
    np.testing.assert_array_equal(pg.signed_llr(y), np.sign(y) * np.log((1 - rounded) / rounded))
    assert pg.weights[-1] == pytest.approx(36.04, abs=0.01)


def test_one_threshold_uniform_has_the_mi_optimum():
    mi = build_readout(SIGMA, "mi1")
    uniform = build_readout(SIGMA, "us1")
    assert uniform.thresholds == mi.thresholds
    assert _uniform_delta(SIGMA, 1) == pytest.approx(mi.thresholds[0], abs=1e-6)


def test_two_bit_thresholds_and_weight_metrics():
    ur, uc, us, mi = (build_readout(SIGMA, name) for name in ("ur2", "uc2", "us2", "mi2"))
    assert ur.mi == uc.mi
    assert ur.unit_scale_rate < uc.unit_scale_rate
    assert us.thresholds == pytest.approx((0.21733, 0.43466, 0.65199), abs=1e-5)
    assert mi.thresholds == pytest.approx((0.1779, 0.3887, 0.7001), abs=1e-4)
    assert mi.mi > us.mi
    for arm in (uc, us, mi):
        assert arm.unit_scale_rate == pytest.approx(arm.mi)
        assert np.all(np.diff(arm.weights) > 0)


def test_calibration_against_ten_million_readouts():
    arms = [build_readout(SIGMA, name) for name in ("pc4", "us2", "mi2")]
    rng = np.random.default_rng([20261110, 99])
    correct_counts = [np.zeros(arm.levels, dtype=np.int64) for arm in arms]
    flipped_counts = [np.zeros_like(counts) for counts in correct_counts]
    chunk, chunks = 100_000, 100
    for _ in range(chunks):
        y = 1 + SIGMA * rng.standard_normal(chunk)
        correct_sign = y >= 0
        for arm, correct, flipped in zip(arms, correct_counts, flipped_counts):
            index = arm.bin_index(y)
            correct += np.bincount(index[correct_sign], minlength=arm.levels)
            flipped += np.bincount(index[~correct_sign], minlength=arm.levels)
    n = chunk * chunks
    for arm, correct, flipped in zip(arms, correct_counts, flipped_counts):
        expected = np.array(C.bin_probs(SIGMA, arm.thresholds))
        observed = np.array([correct, flipped]) / n
        standard_error = np.sqrt(expected * (1 - expected) / n)
        assert np.all(np.abs(observed - expected) <= 4 * standard_error), arm.name


def test_saved_surface_anchor_regression():
    """Use the saved delta and evaluation stream for one or all review chunks."""
    names = ("cont", "mi2", "us2", "ur6")
    arms = [build_readout(SIGMA, name) for name in names]
    delta = 0.21732968607216754
    thresholds = delta * np.arange(1, 4)
    arms[2] = replace(arms[2], delta=delta, thresholds=tuple(thresholds),
                      weights=tuple(C.bin_llr(SIGMA, thresholds)))
    chunks = 30 if os.environ.get("RBD_FULL_ANCHOR_REGRESSION") == "1" else 1
    tasks = [("surface", "matching", 7, 0.03, SIGMA, 4000, [20261104, 2, 7, c], arms)
             for c in range(chunks)]
    if chunks == 1:
        actual = decode_chunk(tasks[0])
    else:
        with Pool(min(4, os.cpu_count() or 1)) as pool:
            actual = np.concatenate(pool.map(decode_chunk, tasks, chunksize=1))
    archive = (ROOT / "docs" / "review" / "2026-11-04-calibration" / "surface" / "fails_full_d7.npz")
    with np.load(archive) as reference:
        indices = [reference["arms"].tolist().index(name) for name in names]
        expected = np.unpackbits(reference["fails"][:, indices], axis=0, count=len(actual))
    np.testing.assert_array_equal(actual.sum(0), expected.sum(0))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("code,decoder", [("surface", "matching"), ("repetition", "ml")])
def test_runner_uses_final_flip_in_sampler_and_decoder(code, decoder):
    d, p, shots, seed = 5, 0.03, 256, [20261110, 73]
    arm = build_readout(SIGMA, "mi2")
    HZ, logical = C.planar_code(d)[1:3] if code == "surface" else C.repetition_memory_code(d)
    _, y, final, detector, truth = C.sample(
        np.random.default_rng(seed), HZ, logical, d, p, SIGMA, shots, final_flip=True,
    )
    llr = arm.signed_llr(y)
    if decoder == "matching":
        H, F = C.spacetime(HZ, logical, d, final_flip=True)
        weight = np.log((1 - p) / p)
        prediction = C.matching_per_shot(H, F, weight, np.abs(llr).reshape(shots, -1), detector)
    else:
        prediction = C.trellis_ml(d, p, llr, final, final_flip=True) > 0

    args = (code, decoder, d, p, SIGMA, shots, seed, [arm])
    actual = decode_chunk(args, final_flip=True)[:, 0]
    np.testing.assert_array_equal(actual, prediction != truth)
    assert np.any(actual != decode_chunk(args)[:, 0])
