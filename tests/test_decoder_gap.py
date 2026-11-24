"""One chunk of the matching-against-ML experiment, at d = 3 with the final flip layer."""
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "feasibility", "readout-bit-depth"))
import common as C
import decoder_gap as G


def test_chunk_repeats_and_continuous_ml_matches_trellis():
    d, p, sigma, shots = 3, 0.06, 0.6, 200
    seed = [20261119, 99, d, 0]
    arms = G.build_arms(sigma)
    first = G.decode_chunk(d, p, sigma, shots, seed, arms)
    second = G.decode_chunk(d, p, sigma, shots, seed, arms)
    assert first.shape == (shots, 2 * len(arms))
    assert np.array_equal(first, second)

    HZ, lz = C.repetition_memory_code(d)
    rng = np.random.default_rng(seed)
    _, y, final, det, truth = C.sample(rng, HZ, lz, d, p, sigma, shots, final_flip=True)
    cont = next(j for j, arm in enumerate(arms) if arm["name"] == "cont")
    llr = G.readout_llr(y, sigma, arms[cont])
    ml = (C.trellis_ml(d, p, llr, final, final_flip=True) > 0) != truth
    assert np.array_equal(first[:, cont], ml)

    H, F = C.spacetime(HZ, lz, d, final_flip=True)
    wdata = float(np.log((1 - p) / p))
    pred = C.matching_per_shot(H, F, wdata, np.abs(llr).reshape(shots, -1), det)
    assert pred.shape == (shots,)
    assert np.array_equal(first[:, len(arms) + cont], pred != truth)
