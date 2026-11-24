"""One paired chunk of the calibrated repetition comparison, at d = 5 with the final flip layer."""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "feasibility" / "readout-bit-depth"))
sys.path.insert(0, str(ROOT / "experiments"))
import common as C
from readout_quantization import build_readout
import repetition_calibrated_gap as G


def test_pair_repeats_and_continuous_columns_match_the_decoders():
    d, p, sigma, shots = 5, 0.06, 0.6, 200
    seed = [20261110, 99, d, 0]
    arms = [build_readout(sigma, name) for name in G.arm_names(1)]
    first = G.decode_pair(d, p, sigma, shots, seed, arms, final_flip=True)
    second = G.decode_pair(d, p, sigma, shots, seed, arms, final_flip=True)
    assert first.shape == (shots, 2 * len(arms))
    assert np.array_equal(first, second)

    HZ, logical = C.repetition_memory_code(d)
    _, y, final, detector, truth = C.sample(
        np.random.default_rng(seed), HZ, logical, d, p, sigma, shots, final_flip=True)
    cont = next(j for j, arm in enumerate(arms) if arm.name == "cont")
    llr = arms[cont].signed_llr(y)
    ml = C.trellis_ml(d, p, llr, final, final_flip=True) > 0
    assert np.array_equal(first[:, cont], ml != truth)

    H, F = C.spacetime(HZ, logical, d, final_flip=True)
    weight = float(np.log((1 - p) / p))
    pred = C.matching_per_shot(H, F, weight, np.abs(llr).reshape(shots, -1), detector)
    assert pred.shape == (shots,)
    assert np.array_equal(first[:, len(arms) + cont], pred != truth)
