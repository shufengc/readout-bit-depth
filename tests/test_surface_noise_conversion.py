"""Check shared-count dependence in the exploratory surface noise conversion."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import surface_equivalent_noise as conversion


def test_weighted_slope_recovers_lines_in_a_batch():
    x = np.array([5., 7., 9., 11.])
    y = np.array([2 + .4*x, -1 - .7*x])
    se = np.array([[.2, .3, .7, .1], [.4, .8, .2, .1]])
    np.testing.assert_allclose(conversion.weighted_slope(x, y, se), [.4, -.7], atol=1e-13)


def test_paired_draws_retain_reference_covariance():
    ka, kc, x = conversion.paired_samples(1000, 100, 80, 70, np.random.default_rng(1), 100000)
    assert [ka[0], kc[0], x[0]] == [100, 80, 70]
    expected_covariance = 55 - 100*80/1000
    assert np.cov(ka[1:], kc[1:])[0, 1] == pytest.approx(expected_covariance, rel=.03)


def test_saved_noise_estimate_matches_independent_weighted_fits():
    settings = json.loads(conversion.SOURCE.read_text())['settings']
    slopes, references = {}, {}
    for setting in settings:
        names = [a['name'] for a in setting['arms']]
        ia, ic = names.index('mi2'), names.index('cont')
        cells = sorted(setting['cells'], key=lambda c: c['d'])
        d = np.array([c['d'] for c in cells])
        n = np.array([c['tally']['n'] for c in cells])
        ka = np.array([c['tally']['k'][ia] for c in cells])
        kc = np.array([c['tally']['k'][ic] for c in cells])
        x = np.array([c['tally']['x'][ia][ic] for c in cells])
        slopes[setting['p']] = np.polyfit(d, np.log(ka/kc), 1, w=np.sqrt(ka*kc/x))[0]
        references[setting['p']] = np.polyfit(d, np.log(kc/n), 1, w=1/np.sqrt(1/kc-1/n))[0]
    derivative = (references[.03] - references[.025]) / .005
    rows = conversion.estimate(settings, 'mi2', draws=3000)
    for row in rows:
        assert row['equivalent_dp'] == pytest.approx(slopes[row['p']]/derivative, rel=1e-10)
        assert row['equivalent_dp_lower_95'] < row['equivalent_dp'] < row['equivalent_dp_upper_95']
        assert row['valid_bootstrap_fraction'] > .99
        assert abs(row['slope_reference_covariance']) > 1e-7
