"""Read package B's distance scan as an equivalent increase of physical noise.

Below threshold ln P_L(cont) is close to linear in d: ln P_L = a + d * g(p).
If a quantized readout acts like continuous readout at a slightly higher
noise p + dp, then ln[P_L(arm)/P_L(cont)] = d * g'(p) * dp + const, which is
B's linear growth. So the per-unit-d slope s_arm that B fits gives

    dp = s_arm / g'(p),   g'(p) ~ [g(0.030) - g(0.025)] / 0.005

All inputs are B's paired counts in
results/2026-11-19-surface-distance-scaling/ratios.csv.
This is a rough, model-based reading: p = 0.030 is near threshold, where
the linear-in-d form is only approximate.

    python experiments/surface_equivalent_noise.py
        -> results/2026-11-23-ldpc-classical/surface_equivalent_noise.csv
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "feasibility", "readout-bit-depth"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
H_HW4 = os.path.join(ROOT, "feasibility", "readout-bit-depth", "parity-check.csv")
RESULTS = os.path.join(ROOT, "results", "2026-11-23-ldpc-classical")
import numpy as np
import pandas as pd

rb = pd.read_csv(os.path.join(ROOT, "results", "2026-11-19-surface-distance-scaling", "ratios.csv"))


def wfit(x, y, se):
    w = 1 / np.asarray(se) ** 2
    X = np.vstack([np.ones_like(x), x]).T
    cov = np.linalg.inv(X.T @ (X * w[:, None]))
    beta = cov @ (X.T @ (w * y))
    return beta[1], np.sqrt(cov[1, 1])


g = {}
for p in (0.025, 0.03):
    c = rb[(rb.p == p) & (rb.arm == "cont")].sort_values("d")
    g[p] = wfit(c.d.values.astype(float), np.log(c.p_l.values), c.p_l_se.values / c.p_l.values)
gprime = (g[0.03][0] - g[0.025][0]) / 0.005
gprime_se = np.hypot(g[0.03][1], g[0.025][1]) / 0.005
print(f"g(0.025) = {g[0.025][0]:.4f}  g(0.030) = {g[0.03][0]:.4f} per unit d;  g'(p) = {gprime:.1f} +- {gprime_se:.1f}")

rows = []
for arm in ("hard", "mi1", "mi2", "mi3", "mi4"):
    for p in (0.025, 0.03):
        r = rb[(rb.p == p) & (rb.arm == arm)].sort_values("d")
        s, s_se = wfit(r.d.values.astype(float), np.log(r.ratio_to_cont.values),
                       np.maximum(r.ratio_se.values / r.ratio_to_cont.values, 1e-4))
        dp = s / gprime
        dp_se = abs(dp) * np.hypot(s_se / s if s else 0, gprime_se / gprime)
        rows.append(dict(arm=arm, reliability_bits=(0 if arm == "hard" else int(arm[2:])),
                         p=p, slope_ln_ratio_per_d=s, slope_se=s_se,
                         equivalent_dp=dp, equivalent_dp_se=dp_se,
                         relative_noise_increase_pct=100 * dp / p,
                         relative_noise_increase_se_pct=100 * dp_se / p))
df = pd.DataFrame(rows)
os.makedirs(RESULTS, exist_ok=True)
df.to_csv(os.path.join(RESULTS, "surface_equivalent_noise.csv"), index=False)
print(df.round(4).to_string())
