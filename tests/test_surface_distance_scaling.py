"""Chunk task of experiments/surface_distance_scaling.py on a small surface code. Run with pytest from
the repository root."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import surface_distance_scaling as S

C = S.C
P, D, SHOTS, SETTING = 0.03, 3, 1500, 1


def arms():
    return S.build_arms(C.sigma_for_flip(P), bits=(2,))


def test_arms_are_ordered_by_mutual_information():
    a = arms()
    assert [x["name"] for x in a] == ["hard", "mi2", "cont"]
    assert a[0]["mi"] < a[1]["mi"] < a[2]["mi"]
    assert len(a[1]["thr"]) == 3 and len(a[1]["llr"]) == 4


def test_chunk_is_deterministic_and_chunks_differ():
    a = arms()
    one = S.task((SETTING, D, 0, SHOTS, P, a, S.STREAM_TEST))[3]
    two = S.task((SETTING, D, 0, SHOTS, P, a, S.STREAM_TEST))[3]
    other = S.task((SETTING, D, 1, SHOTS, P, a, S.STREAM_TEST))[3]
    assert one["n"] == SHOTS
    assert np.array_equal(one["k"], two["k"]) and np.array_equal(one["x"], two["x"])
    assert not (np.array_equal(one["k"], other["k"]) and np.array_equal(one["x"], other["x"]))


def test_hard_readout_is_no_better_than_continuous():
    a = arms()
    names = [x["name"] for x in a]
    t = S.task((SETTING, D, 0, SHOTS, P, a, S.STREAM_TEST))[3]
    k = dict(zip(names, t["k"]))
    assert k["hard"] >= k["cont"] > 0
    r, se = S.DS.ratio(t, names.index("hard"), names.index("cont"))
    assert r > 1 and se > 0
    assert S.DS.ratio(t, names.index("cont"), names.index("cont")) == (1.0, 0.0)


def test_hard_arm_equals_a_direct_decode_of_the_declared_seed_stream():
    """The chunk draws from [SEED, stream, d, setting, c] under the final flip convention."""
    a = arms()
    t = S.task((SETTING, D, 0, SHOTS, P, a, S.STREAM_TEST))[3]
    _, HZ, lz, _ = C.planar_code(D)
    mc, n = HZ.shape
    H, F = C.spacetime(HZ, lz, D, final_flip=True)
    rng = np.random.default_rng([S.SEED, S.STREAM_TEST, D, SETTING, 0])
    _, _, _, det, truth = C.sample(rng, HZ, lz, D, P, C.sigma_for_flip(P), SHOTS, final_flip=True)
    w = np.log((1 - P) / P)
    pred = C.matching_fixed(H, F, w, w, D, n, mc).decode_batch(det)[:, 0]
    assert int(np.sum(pred != truth)) == int(t["k"][0])
