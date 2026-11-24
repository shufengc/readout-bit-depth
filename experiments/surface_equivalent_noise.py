"""Estimate an exploratory noise shift from paired surface-distance counts.

The local model is log P_L(cont) = a + d*g(p). A quantizer's log-ratio slope
s corresponds to dp = s/g'(p). The derivative uses p=0.025 and p=0.030.
A paired multinomial bootstrap recomputes both slopes and their weights.
This propagates their shared reference fluctuations. The two-noise linear
model remains an approximation near threshold.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from paired_stats import ratio_stats

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/2026-11-19-surface-distance-scaling/raw.json'
OUTPUT = ROOT / 'results/2026-11-23-ldpc-classical/surface_equivalent_noise.csv'
DRAWS = 10000
SEED = 20261123


def weighted_slope(x, y, se):
    """Fit a line along the last axis, including a free intercept."""
    x, y, se = np.asarray(x), np.asarray(y), np.asarray(se)
    with np.errstate(divide='ignore', invalid='ignore'):
        w = 1 / se**2
        center = np.sum(w*x, axis=-1, keepdims=True) / np.sum(w, axis=-1, keepdims=True)
        return np.sum(w*(x-center)*y, axis=-1) / np.sum(w*(x-center)**2, axis=-1)


def paired_samples(n, ka, kc, x, rng, draws):
    ratio_stats(n, ka, kc, x)
    both = (ka + kc - x) // 2
    counts = np.array([n-ka-kc+both, ka-both, kc-both, both])
    samples = np.vstack([counts, rng.multinomial(n, counts/n, size=draws)])
    return samples[:, 1]+samples[:, 3], samples[:, 2]+samples[:, 3], samples[:, 1]+samples[:, 2]


def estimate(settings, arm, *, draws=DRAWS, seed=SEED):
    rng = np.random.default_rng(seed)
    fits = {}
    for setting in settings:
        p = setting['p']
        names = [a['name'] for a in setting['arms']]
        ia, ic = names.index(arm), names.index('cont')
        cells = sorted(setting['cells'], key=lambda c: c['d'])
        ds = np.array([c['d'] for c in cells])
        samples, ns = [], []
        for cell in cells:
            t = cell['tally']
            ns.append(t['n'])
            samples.append(paired_samples(t['n'], t['k'][ia], t['k'][ic], t['x'][ia][ic], rng, draws))
        ka, kc, x = np.array(samples).transpose(1, 2, 0)
        n = np.array(ns)
        with np.errstate(divide='ignore', invalid='ignore'):
            log_ratio = np.log(ka/kc)
            ratio_se = np.sqrt(x/(ka*kc))
            reference_se = np.sqrt(1/kc-1/n)
            reference_log = np.log(kc/n)
        fits[p] = (weighted_slope(ds, log_ratio, ratio_se),
                   weighted_slope(ds, reference_log, reference_se))
    if set(fits) != {0.025, 0.03}:
        raise ValueError('Noise conversion requires the declared two surface settings')
    derivative = (fits[0.03][1] - fits[0.025][1]) / .005
    rows = []
    for p in sorted(fits):
        slope = fits[p][0]
        with np.errstate(divide='ignore', invalid='ignore'):
            loss = slope / derivative
        valid = np.isfinite(loss[1:]) & np.isfinite(slope[1:]) & (derivative[1:] > 0)
        fraction = float(valid.mean())
        accepted = fraction >= .99
        draws_loss = loss[1:][valid]
        interval = np.quantile(draws_loss, [.025, .975]) if accepted else [np.nan, np.nan]
        se = float(np.std(draws_loss, ddof=1)) if accepted else np.nan
        covariance = float(np.cov(slope[1:][valid], derivative[1:][valid])[0, 1]) if valid.sum() > 1 else np.nan
        slope_se = float(np.std(slope[1:][valid], ddof=1)) if valid.sum() > 1 else np.nan
        rows.append(dict(arm=arm, reliability_bits=0 if arm == 'hard' else int(arm[2:]),
                         p=p, slope_ln_ratio_per_d=slope[0], slope_se=slope_se,
                         equivalent_dp=loss[0], equivalent_dp_se=se,
                         equivalent_dp_lower_95=interval[0], equivalent_dp_upper_95=interval[1],
                         relative_noise_increase_pct=100*loss[0]/p,
                         relative_noise_increase_se_pct=100*se/p,
                         slope_reference_covariance=covariance,
                         bootstrap_draws=draws, valid_bootstrap_fraction=fraction,
                         interval_status='available' if accepted else 'unresolved',
                         interval_method='paired multinomial bootstrap with both slopes refitted',
                         interpretation='exploratory two-noise linear approximation'))
    return rows


def main():
    settings = json.loads(SOURCE.read_text())['settings']
    rows = []
    for i, arm in enumerate(('hard', 'mi1', 'mi2', 'mi3', 'mi4')):
        rows.extend(estimate(settings, arm, seed=SEED+i))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT, index=False)
    print(pd.DataFrame(rows)[['arm', 'p', 'equivalent_dp', 'equivalent_dp_se', 'valid_bootstrap_fraction']].to_string(index=False))


if __name__ == '__main__':
    main()
