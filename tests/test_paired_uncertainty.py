"""Regression checks for paired ratios and the SNR conversion."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
from paired_stats import ratio_stats, classify
from ldpc_length_scan import restore_paired_counts, loss_estimate, loss_bootstrap


def test_saved_large_ratio_includes_denominator_uncertainty():
    result = ratio_stats(25000, 1495, 14, 1481)
    assert result['ratio'] == pytest.approx(106.7857142857)
    assert result['se'] == pytest.approx(28.4057376765)


def test_ratio_delta_matches_covariance_of_joint_outcomes():
    cells = np.array([6000, 800, 200, 3000])
    n = cells.sum()
    a, b = (cells[1] + cells[3]) / n, (cells[2] + cells[3]) / n
    covariance = (cells[3] / n - a*b) / n
    variance = a*(1-a)/(n*b*b) + a*a*b*(1-b)/(n*b**4) - 2*a*covariance/b**3
    result = ratio_stats(n, int(n*a), int(n*b), cells[1]+cells[2])
    assert result['se'] ** 2 == pytest.approx(variance)
    samples = np.random.default_rng(9).multinomial(n, cells/n, size=30000)
    observed = (samples[:, 1]+samples[:, 3]) / (samples[:, 2]+samples[:, 3])
    assert np.std(observed, ddof=1) == pytest.approx(result['se'], rel=0.03)


def test_legacy_count_recovery_and_repeat_analysis():
    df = pd.DataFrame([
        dict(n=2400, ebn0_db=2.0, frames=25000, arm='mi1', failures=1495, ratio_se=2.6661766173871606),
        dict(n=2400, ebn0_db=2.0, frames=25000, arm='cont', failures=14, ratio_se=0.0),
    ])
    corrected = restore_paired_counts(df)
    row = corrected.iloc[0]
    assert row.only_quantized_fails == 1481
    assert row.only_continuous_fails == 0
    assert row.both_fail == 14
    assert row.ratio_se == pytest.approx(28.4057376765)
    pd.testing.assert_frame_equal(corrected, restore_paired_counts(corrected))


def test_snr_bootstrap_recomputes_shared_reference_and_slope():
    tables = np.array([[23000, 1000, 20, 980], [23505, 1481, 0, 14]])
    frames = np.array([25000, 25000])
    _, conditional_se, slope, _ = loss_estimate(tables, frames, 0.25)
    result = loss_bootstrap(tables, frames, 0.25, seed=78, draws=20000)
    assert result['bootstrap_valid_fraction'] > 0.99
    assert result['bler_cont_slope_se'] > 0
    # The reference-rate and slope fluctuations change the uncertainty.
    assert abs(result['equivalent_loss_db_se'] - conditional_se/slope) > 1e-4
    assert result['equivalent_loss_db_lower_95'] < result['equivalent_loss_db_upper_95']


def test_zero_counts_remain_unresolved_and_bad_pairs_fail():
    row = ratio_stats(100, 0, 3, 3)
    assert classify(row['lower_95'], row['upper_95']) == 'unresolved'
    assert classify(1.038, 1.063) == 'unresolved'
    assert classify(1.01, 1.04) == 'within'
    assert classify(1.06, 1.08) == 'beyond'
    with pytest.raises(ValueError):
        ratio_stats(100, 4, 2, 1)


def test_zero_disagreements_do_not_prove_population_equality():
    row = ratio_stats(100, 1, 1, 0)
    assert classify(row['lower_95'], row['upper_95']) == 'unresolved'
    assert ratio_stats(100, 1, 1, 0, identical=True)['upper_95'] == 1
    sparse = ratio_stats(100, 2, 1, 1)
    assert classify(sparse['lower_95'], sparse['upper_95']) == 'unresolved'
    tables = np.array([[90, 0, 0, 10], [95, 0, 0, 5]])
    result = loss_bootstrap(tables, [100, 100], 0.25, seed=78, draws=1000)
    assert np.isnan(result['equivalent_loss_db_se'])
    assert result['bootstrap_valid_fraction'] == 0
