"""Monte Carlo BLER simulation for the quantized-AWGN LDPC experiments.

Package D. One config = (quantizer method, total bits, LLR mode, decoder).
The all-zero codeword is sent: the channel, every quantizer here and every
decoder are output-symmetric, so BLER does not depend on the codeword
(checked against random codewords in selfcheck.py).
"""
import zlib
import numpy as np
from . import channel as ch
from .decoders import LDPCDecoder

RATE = 0.5
TARGET_BLER = 1e-2


def make_llr_fn(cfg, sigma, rate=RATE):
    """Return a function y -> decoder input LLR for this config and sigma."""
    bits = cfg["n_bits"]
    method = cfg.get("method", "mi_opt")
    mode = cfg.get("llr_mode", "exact")
    if bits is None:
        q = ch.Continuous(sigma)
        if mode == "exact":
            return q.quantize
        if mode == "scaled":
            s = cfg["llr_scale"]
            return lambda y: s * q.quantize(y)
        raise ValueError(mode)
    if mode == "fixed_design":
        # thresholds AND LLR table designed once at cfg['design_db'] and used
        # at every operating point, as a fixed ADC + lookup table would be
        sd = ch.sigma_from_ebn0(cfg["design_db"], rate)
        return ch.design_quantizer(sd, bits, method).quantize
    if cfg.get("backend") == "A":
        from . import readout_a as quantizer_a
        if mode != "exact":
            raise ValueError("backend A supports llr_mode exact only")
        return quantizer_a.design_quantizer(sigma, bits, method).quantize
    q = ch.design_quantizer(sigma, bits, method)
    if mode == "exact":
        pass
    elif mode == "midpoint":
        q.set_llr_mode("midpoint")
    elif mode == "mismatch":
        # LLR table computed for an SNR off by cfg['mismatch_db'] dB
        sa = ch.sigma_from_ebn0(ch.ebn0_from_sigma(sigma, rate) + cfg["mismatch_db"], rate)
        q.set_llr_mode("mismatch", sigma_assumed=sa)
    else:
        raise ValueError(mode)
    return q.quantize


def cfg_name(cfg):
    b = "cont" if cfg["n_bits"] is None else f"{cfg['n_bits']}b"
    parts = [cfg.get("method", "") if cfg["n_bits"] not in (None, 1) else ("hard" if cfg["n_bits"] == 1 else "continuous"),
             b, cfg.get("llr_mode", "exact"), cfg.get("decoder", "spa")]
    if "mismatch_db" in cfg:
        parts.append(f"mm{cfg['mismatch_db']:+g}dB")
    if "design_db" in cfg:
        parts.append(f"des{cfg['design_db']:g}dB")
    if "llr_scale" in cfg:
        parts.append(f"x{cfg['llr_scale']:g}")
    if cfg.get("backend") == "A":
        parts.append("A")
    return "|".join(parts)


def run_point(dec, cfg, ebn0_db, rng, target_errors=150, max_frames=60000,
              batch=1000, max_iter=50, rate=RATE):
    sigma = ch.sigma_from_ebn0(ebn0_db, rate)
    llr_fn = make_llr_fn(cfg, sigma, rate)
    frames = berr = biterr = iters = 0
    while frames < max_frames and berr < target_errors:
        y = 1.0 + sigma * rng.standard_normal((batch, dec.n))
        bits, it, _ = dec.decode(llr_fn(y), algo=cfg.get("decoder", "spa"),
                                 max_iter=max_iter)
        e = bits.astype(bool)
        berr += int(e.any(axis=1).sum())
        biterr += int(e.sum())
        iters += int(it.sum())
        frames += batch
    return dict(ebn0_db=ebn0_db, frames=frames, block_errors=berr,
                bit_errors=biterr, bler=berr / frames,
                ber=biterr / (frames * dec.n), avg_iter=iters / frames)


def sweep(H, cfg, grid, stop_bler=1e-3, seed=0, **kw):
    """Sweep Eb/N0 upward; stop once BLER falls below stop_bler."""
    dec = LDPCDecoder(H)
    rng = np.random.default_rng([seed, zlib.crc32(cfg_name(cfg).encode())])
    grid = list(grid)
    step = grid[1] - grid[0]
    rows = []

    def run(e):
        r = run_point(dec, cfg, float(e), rng, **kw)
        r.update(config=cfg_name(cfg), **{k: v for k, v in cfg.items()})
        return r

    for e in grid:
        rows.append(run(e))
        if rows[-1]["bler"] < stop_bler:
            break
    # if the grid started too high, extend downward until BLER > target
    e = grid[0]
    while rows and min(rows, key=lambda r: r["ebn0_db"])["bler"] < 3 * TARGET_BLER and e > -1:
        e = round(e - step, 6)
        rows.insert(0, run(e))
    return sorted(rows, key=lambda r: r["ebn0_db"])


def _cross_linear(x, b, target):
    b = np.clip(b, 1e-9, 1)
    for i in range(len(b) - 1):
        if b[i] >= target > b[i + 1]:
            y0, y1 = np.log10(b[i]), np.log10(b[i + 1])
            return x[i] + (np.log10(target) - y0) * (x[i + 1] - x[i]) / (y1 - y0)
    return np.nan


def _cross_quadfit(x, b, n, target):
    """Weighted quadratic fit of log10 BLER vs Eb/N0 on the (up to) four
    points nearest the crossing, solved for log10 BLER = log10 target.
    Removes most of the bias of straight-line interpolation on a 0.25 dB grid."""
    ok = (b > 0) & (b < 0.5)
    x, b, n = x[ok], b[ok], n[ok]
    if len(x) < 3:
        return _cross_linear(x, b, target)
    lt = np.log10(target)
    order = np.argsort(np.abs(np.log10(b) - lt))[:4]
    xs, bs, ns = x[order], b[order], n[order]
    if not (bs.max() >= target >= bs.min()):
        return np.nan
    w = np.sqrt(bs * ns / (1 - bs))  # 1 / sd of ln(bler)
    c = np.polyfit(xs, np.log10(bs), 2 if len(xs) >= 3 else 1, w=w)
    roots = np.roots(c - np.r_[np.zeros(len(c) - 1), lt])
    roots = roots[np.isreal(roots)].real
    roots = roots[(roots >= xs.min() - 0.05) & (roots <= xs.max() + 0.05)]
    if roots.size == 0:
        return _cross_linear(np.sort(x), b[np.argsort(x)], target)
    lin = _cross_linear(np.sort(x), b[np.argsort(x)], target)
    return roots[np.argmin(np.abs(roots - lin))] if np.isfinite(lin) else roots[0]


def ebn0_at_bler(ebn0, bler, frames, target=TARGET_BLER, n_boot=300, seed=0):
    """Eb/N0 where BLER crosses target, from a weighted quadratic fit, with a
    68% interval from a parametric (binomial) bootstrap of the error counts."""
    x = np.asarray(ebn0, float)
    b = np.asarray(bler, float)
    n = np.asarray(frames, float)
    s = np.argsort(x)
    x, b, n = x[s], b[s], n[s]
    mid = _cross_quadfit(x, b, n, target)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        bb = rng.binomial(n.astype(int), b) / n
        v = _cross_quadfit(x, bb, n, target)
        if np.isfinite(v):
            boots.append(v)
    if len(boots) < 10:
        return mid, np.nan, np.nan
    lo, hi = np.percentile(boots, [16, 84])
    return mid, lo, hi
