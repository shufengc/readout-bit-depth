"""Paired failure-rate ratios from counts of joint binary outcomes."""

import math

Z95 = 1.959963984540054


def ratio_stats(n, ka, kc, discordant, *, identical=False):
    """Return the paired delta standard error and log-normal 95 percent interval."""
    n, ka, kc, discordant = map(int, (n, ka, kc, discordant))
    if n <= 0 or min(ka, kc, discordant) < 0 or max(ka, kc, discordant) > n:
        raise ValueError("Counts are outside the sample")
    both_twice = ka + kc - discordant
    if both_twice % 2 or both_twice < 0:
        raise ValueError("Counts do not define a paired binary table")
    both = both_twice // 2
    if both > min(ka, kc) or ka + kc - both > n:
        raise ValueError("Paired cells are inconsistent")
    if identical and (ka != kc or discordant):
        raise ValueError('Identical arms must have identical failure indicators')
    if identical:
        return {'ratio': 1.0, 'se': 0.0, 'log_se': 0.0, 'lower_95': 1.0, 'upper_95': 1.0}
    if not ka or not kc:
        return {"ratio": ka / kc if kc else math.nan, "se": math.nan,
                "log_se": math.nan, "lower_95": math.nan, "upper_95": math.nan}
    ratio = ka / kc
    if not discordant:
        return {'ratio': ratio, 'se': math.nan, 'log_se': math.nan,
                'lower_95': math.nan, 'upper_95': math.nan}
    log_se = math.sqrt(discordant / (ka * kc))
    return {"ratio": ratio, "se": ratio * log_se, "log_se": log_se,
            "lower_95": ratio * math.exp(-Z95 * log_se),
            "upper_95": ratio * math.exp(Z95 * log_se)}


def classify(lower, upper, margin=1.05):
    if not math.isfinite(lower) or not math.isfinite(upper):
        return "unresolved"
    return "within" if upper <= margin else "beyond" if lower > margin else "unresolved"
