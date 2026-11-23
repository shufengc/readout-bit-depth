"""Classical counterpart of package B's distance scan.

Question: on a (3,6)-regular LDPC code decoded with BP, does the penalty of a
quantized readout, measured as BLER(arm) / BLER(continuous) at a fixed
channel, grow with block length the way B's surface-code ratio grows with d?
And is the penalty in dB of channel SNR constant in n?

All arms (A's mi1, mi2, mi3 and continuous; B's naming: reliability bits)
decode the same noise. Two Eb/N0 points per code give the local slope of
ln BLER(cont) per dB, which converts a ratio into an equivalent SNR loss:

    loss_dB = ln(ratio) / ( -d ln BLER_cont / d Eb/N0 )

    python experiments/ldpc_length_scan.py          run and analyze
    python experiments/ldpc_length_scan.py analyze  rebuild length_scan.csv from the raw counts
"""
import time
import os
import sys
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "feasibility", "readout-bit-depth"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
H_HW4 = os.path.join(ROOT, "feasibility", "readout-bit-depth", "parity-check.csv")
RESULTS = os.path.join(ROOT, "results", "2026-11-23-ldpc-classical")

from multiprocessing import Pool

import numpy as np
import pandas as pd

import readout_quantization as RQ
from classical_ldpc import channel as ch
from classical_ldpc import codes as lc
from classical_ldpc.decoders import LDPCDecoder
from paired_stats import ratio_stats

NS = [150, 300, 600, 1200, 2400]
EBN0 = [1.75, 2.0]
ARMS = ["mi1", "mi2", "mi3", "cont"]
TARGET_CONT_ERRORS = 400
MAX_BITS = 6.0e7          # frames * n cap per (n, Eb/N0) cell
OUT = RESULTS


def code_for(n):
    if n == 600:
        return lc.load_H(H_HW4), "HW4"
    path = os.path.join(OUT, "codes", f"H_peg_{n}.csv")  # HW4 format: column indices per check
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # first seed whose PEG code has girth >= 6 and full rank
        seed = 0
        while True:
            seed += 1
            H = lc.peg_regular(n, 3, 6, seed=seed)
            if lc.girth(H) >= 6 and lc.gf2_rank(H) == H.shape[0]:
                break
        np.savetxt(path, np.array([np.flatnonzero(r) for r in H]), fmt="%d", delimiter=",")
    return lc.load_H(path), "PEG"


def cell(args):
    n, e = args
    H, src = code_for(n)
    dec = LDPCDecoder(H)
    sigma = ch.sigma_from_ebn0(e, 0.5)
    ro = {k: RQ.build_readout(float(sigma), k) for k in ARMS}
    rng = np.random.default_rng([20261123, n, int(round(100 * e))])
    batch = max(200, int(400000 // n))
    F = {k: [] for k in ARMS}
    frames = 0
    t0 = time.time()
    while frames * n < MAX_BITS:
        y = 1.0 + sigma * rng.standard_normal((batch, n))
        for k in ARMS:
            b, _, _ = dec.decode(ro[k].signed_llr(y), algo="spa")
            F[k].append(b.any(axis=1))
        frames += batch
        if sum(f.sum() for f in F["cont"]) >= TARGET_CONT_ERRORS:
            break
    F = {k: np.concatenate(v) for k, v in F.items()}
    rows = []
    fc = F["cont"]
    for k in ARMS:
        f = F[k]
        nf = len(f)
        p, pc = f.mean(), fc.mean()
        a = int((f & ~fc).sum()); b_ = int((~f & fc).sum())
        statistics = ratio_stats(nf, int(f.sum()), int(fc.sum()), a + b_, identical=k == 'cont')
        rows.append(dict(n=n, code=src, girth=lc.girth(H) if k == "cont" else None, ebn0_db=e,
                         frames=nf, arm=k,
                         reliability_bits=(None if k == "cont" else int(k[2:])),
                         failures=int(f.sum()), bler=p, ratio_to_cont=statistics['ratio'], ratio_se=statistics['se'],
                         ratio_lower_95=statistics['lower_95'], ratio_upper_95=statistics['upper_95'],
                         continuous_failures=int(fc.sum()), only_quantized_fails=a, only_continuous_fails=b_,
                         both_fail=int((f & fc).sum()), pair_counts_source='observed',
                         seconds=time.time() - t0))
    print(f"n={n} Eb/N0={e} frames={frames} cont errors={int(fc.sum())} {time.time() - t0:.0f}s", flush=True)
    return rows


def restore_paired_counts(df):
    """Recover legacy discordance from its saved difference SE, with integer checks."""
    rows = []
    for _, r in df.iterrows():
        row = r.to_dict()
        continuous = df[(df.n == r.n) & (df.ebn0_db == r.ebn0_db) & (df.arm == 'cont')].iloc[0]
        nf, ka, kc = int(r.frames), int(r.failures), int(continuous.failures)
        if int(continuous.frames) != nf:
            raise ValueError('Paired arms have different sample counts')
        if 'only_quantized_fails' not in row or pd.isna(row['only_quantized_fails']):
            x_float = (float(r.ratio_se) * kc) ** 2 + (ka - kc) ** 2 / nf
            x = int(round(x_float))
            if abs(x_float - x) > 1e-5:
                raise ValueError('Legacy precision does not identify an integer discordance')
            ratio_stats(nf, ka, kc, x)
            row.update(only_quantized_fails=(x + ka - kc) // 2,
                       only_continuous_fails=(x - ka + kc) // 2,
                       both_fail=(ka + kc - x) // 2, pair_counts_source='legacy_difference_se',
                       legacy_ratio_se=float(r.ratio_se))
        else:
            x = int(row['only_quantized_fails'] + row['only_continuous_fails'])
            if ka != int(row['both_fail'] + row['only_quantized_fails']) or kc != int(row['both_fail'] + row['only_continuous_fails']):
                raise ValueError('Stored paired counts disagree with failure totals')
        statistics = ratio_stats(nf, ka, kc, x, identical=r.arm == 'cont')
        target_hit = kc >= TARGET_CONT_ERRORS
        cap_hit = nf * int(r.n) >= MAX_BITS
        stop_reason = ('error_target_and_bit_cap' if target_hit and cap_hit else
                       'error_target' if target_hit else 'bit_cap' if cap_hit else 'unknown')
        row.update(continuous_failures=kc, ratio_to_cont=statistics['ratio'], ratio_se=statistics['se'],
                   ratio_lower_95=statistics['lower_95'], ratio_upper_95=statistics['upper_95'],
                   stop_reason=stop_reason, interval_method='paired_delta_approximate')
        rows.append(row)
    return pd.DataFrame(rows)


def loss_estimate(counts, frames, delta_db):
    """Estimate weighted log ratio and slope from paired tables at two SNRs.

    Last dimensions are SNR and [neither, quantized only, continuous only, both].
    Leading dimensions can index bootstrap draws.
    """
    counts = np.asarray(counts, dtype=float)
    ka = counts[..., 1] + counts[..., 3]
    kc = counts[..., 2] + counts[..., 3]
    x = counts[..., 1] + counts[..., 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        variances = x / (ka * kc)
        inverse = 1 / np.maximum(variances, 1e-30)
        weights = inverse / inverse.sum(axis=-1, keepdims=True)
        mean = (weights * np.log(ka / kc)).sum(axis=-1)
        mean_se = np.sqrt((weights ** 2 * variances).sum(axis=-1))
        pc = kc / np.asarray(frames)
        slope = np.log(pc[..., 0] / pc[..., 1]) / delta_db
        loss = mean / slope
    valid = ((ka > 0) & (kc > 0) & (x > 0)).all(axis=-1)
    mean, mean_se, loss = (np.where(valid, value, np.nan) for value in (mean, mean_se, loss))
    return mean, mean_se, slope, loss


def loss_bootstrap(tables, frames, delta_db, seed, draws=10000):
    """Resample paired cells, jointly recomputing ratios, weights and SNR slopes."""
    rng = np.random.default_rng(seed)
    samples = np.stack([rng.multinomial(int(n), table / n, size=draws)
                        for table, n in zip(tables, frames)], axis=1)
    _, _, slopes, losses = loss_estimate(samples, frames, delta_db)
    valid = np.isfinite(losses) & (slopes > 0)
    fraction = float(valid.mean())
    if fraction < 0.99:
        finite_slopes = slopes[np.isfinite(slopes)]
        return dict(equivalent_loss_db_se=np.nan, equivalent_loss_db_lower_95=np.nan,
                    equivalent_loss_db_upper_95=np.nan, bootstrap_valid_fraction=fraction,
                    bler_cont_slope_se=float(np.std(finite_slopes, ddof=1)) if len(finite_slopes) > 1 else np.nan)
    lo, hi = np.quantile(losses[valid], [0.025, 0.975])
    return dict(equivalent_loss_db_se=float(np.std(losses[valid], ddof=1)),
                equivalent_loss_db_lower_95=float(lo), equivalent_loss_db_upper_95=float(hi),
                bootstrap_valid_fraction=fraction, bler_cont_slope_se=float(np.std(slopes[valid], ddof=1)))


def analyze(df):
    """Equivalent dB loss per arm and n, using the local slope of BLER_cont."""
    out = []
    for n, g in df.groupby("n"):
        c = g[g.arm == "cont"].sort_values("ebn0_db")
        e0, e1 = c.ebn0_db.values
        for k in ARMS[:-1]:
            r = g[g.arm == k].sort_values("ebn0_db")
            frames = r.frames.to_numpy(dtype=int)
            tables = np.array([[int(v.frames - v.only_quantized_fails - v.only_continuous_fails - v.both_fail),
                                int(v.only_quantized_fails), int(v.only_continuous_fails), int(v.both_fail)]
                               for v in r.itertuples()])
            lrm, lrm_se, slope, loss = loss_estimate(tables, frames, e1-e0)
            uncertainty = loss_bootstrap(tables, frames, e1-e0, [20261123, int(n), int(k[2:])])
            out.append(dict(n=n, arm=k, reliability_bits=int(k[2:]), stored_bits=int(k[2:]) + 1,
                            ln_ratio=lrm, ln_ratio_se=lrm_se,
                            ratio_at_1p75dB=r.ratio_to_cont.values[0],
                            ratio_at_2p0dB=r.ratio_to_cont.values[1],
                            bler_cont_slope_nats_per_db=slope,
                            equivalent_loss_db=loss, **uncertainty))
    return pd.DataFrame(out)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    raw_path = os.path.join(OUT, "length_scan_raw.csv")
    if "analyze" not in sys.argv:
        jobs = [(n, e) for n in NS[::-1] for e in EBN0]  # big codes first
        with Pool(os.cpu_count()) as p:
            rows = sum(p.map(cell, jobs, chunksize=1), [])
        pd.DataFrame(rows).to_csv(raw_path, index=False)
    df = pd.read_csv(raw_path)
    if 'only_quantized_fails' not in df:
        legacy_path = os.path.join(OUT, 'length_scan_raw_legacy.csv')
        if not os.path.exists(legacy_path):
            shutil.copyfile(raw_path, legacy_path)
    df = restore_paired_counts(df)
    df.to_csv(raw_path, index=False)
    a = analyze(df)
    a.to_csv(os.path.join(OUT, "length_scan.csv"), index=False)
    print(a.round(4).to_string())
