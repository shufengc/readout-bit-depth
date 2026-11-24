"""Paired loss decomposition, saved-input guards and channel conventions."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import repetition_calibrated_gap as G
import repetition_analysis as A


def saved():
    return json.loads((ROOT / "results/repetition-calibrated-gap/raw.json").read_text())


def test_decomposition_uncertainty_matches_joint_sample_covariance():
    # Columns are quantized ML, matching, continuous ML. All joint patterns occur.
    patterns = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype(bool)
    failures = np.repeat(patterns, [1800, 100, 170, 80, 200, 90, 110, 400], axis=0)
    t = G.C.tally(failures)
    result = A.loss_decomposition(t, 0, 1, 2)
    readout = failures[:, 0].astype(float) - failures[:, 2]
    decoder = failures[:, 1].astype(float) - failures[:, 0]
    covariance = np.cov(np.stack([readout, decoder]), bias=True) / len(failures)
    assert result["readout_decoder_covariance"] == pytest.approx(covariance[0, 1])
    assert result["readout"]["difference"] + result["decoder"]["difference"] == pytest.approx(result["total"]["difference"])
    assert result["total"]["standard_error"] ** 2 == pytest.approx(covariance.sum())
    assert result["total"]["standard_error"] ** 2 != pytest.approx(np.trace(covariance))
    identity = A.loss_decomposition(t, 2, 1, 2)
    assert identity["readout"]["normal_95"] == [0, 0]
    assert identity["readout_decoder_covariance"] == 0


def test_zero_discordance_is_unresolved_without_structural_identity():
    t = G.C.tally(np.array([[0, 0], [1, 1], [0, 0]], bool))
    row = A.comparison(t, 0, 1)
    assert row["ratio"] == 1 and row["target_1p05"] == "unresolved"
    assert row["normal_95"] is None
    assert A.comparison(t, 0, 0)["upper_95"] == 1


@pytest.mark.parametrize("corruption", ["fractional", "budget", "order", "duplicate", "parity", "round", "baseline", "noise"])
def test_saved_input_validation_rejects_corruption(corruption):
    raw = saved()
    A.validate_raw(raw)
    t = raw["cells"][0]["tally"]
    if corruption == "fractional":
        t["k"][0] += 0.5
    elif corruption == "budget":
        t["n"] -= 1
    elif corruption == "order":
        raw["cells"][0]["arms"][0] = "cont"
    elif corruption == "duplicate":
        raw["cells"][1] = deepcopy(raw["cells"][0])
    elif corruption == "parity":
        t["x"][0][1] += 1
        t["x"][1][0] += 1
    elif corruption == "round":
        raw["meta"]["final_flip"] = "False"
    elif corruption == "baseline":
        # Permute a valid joint table, preserving every within-table invariant.
        t = raw["cells"][1]["tally"]
        order = np.arange(18)
        order[[0, 2]] = order[[2, 0]]
        t["k"] = np.array(t["k"])[order].tolist()
        t["x"] = np.array(t["x"])[np.ix_(order, order)].tolist()
    else:
        raw["meta"]["sigma"] = 0.64
    with pytest.raises(ValueError):
        A.validate_raw(raw)


@pytest.mark.parametrize("value", ["0.64", "0.56", "nan", "inf", "bad"])
def test_sigma_parser_rejects_silent_rounding(value):
    with pytest.raises(G.argparse.ArgumentTypeError):
        G.parse_sigma(value)


def test_mismatched_rows_have_no_true_channel_loss_decomposition():
    rows = A.cell_rows(saved()["cells"][0])
    assert rows["mi1"]["trellis_model"] == "true_channel_ml"
    assert rows["mi1"]["decomposition"] is not None
    for name in ("ur1", "pg1", "pz1"):
        assert rows[name]["trellis_model"] == "mismatched_likelihood"
        assert rows[name]["decomposition"] is None


@pytest.mark.parametrize("final_flip", [False, True])
def test_calibrated_trellis_matches_enumeration_for_each_family(final_flip):
    d, sigma, p = 3, 0.6, 0.06
    arms = [G.build_readout(sigma, name) for name in ("hard", "cont", "uc2", "pc2", "us2", "mi2")]
    seed = [730, int(final_flip)]
    H, logical = G.C.repetition_memory_code(d)
    _, y, final, _, truth = G.C.sample(np.random.default_rng(seed), H, logical, d, p, sigma, 30, final_flip=final_flip)
    failures = G.decode_pair(d, p, sigma, 30, seed, arms, final_flip=final_flip)
    for j, arm in enumerate(arms):
        odds = G.C.brute_force_ml(d, d, p, arm.signed_llr(y), final, final_flip=final_flip)
        assert np.array_equal(failures[:, j], (odds > 0) != truth)
