"""Figures of package D.   python experiments/ldpc_figures.py [results dir]

Reads LDPC results, the completed surface grid and the final-flip repetition run.
Figure 6 requires all three current inputs and records their source hashes.
"""
import json
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "feasibility", "readout-bit-depth"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from classical_ldpc import channel as ch
from cross_system_readout import load_panels
from repetition_analysis import write_json

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "2026-11-23-ldpc-classical")
A_DIR = os.path.join(ROOT, "results", "member-a")
B_RATIOS = os.path.join(ROOT, "results", "2026-11-19-surface-distance-scaling", "ratios.csv")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

# palette: categorical slots in fixed order; ordinal blue ramp for bit depth
C_MI, C_UY, C_UP = "#2a78d6", "#eb6834", "#1baf7a"
C_VIOLET, C_RED = "#6250d6", "#e34948"
BLUE_RAMP = {1: "#86b6ef", 2: "#5598e7", 3: "#2a78d6", 4: "#1c5cab", "inf": "#0d366b"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
QCOL = {"mi_opt": C_MI, "uniform_y": C_UY, "uniform_p": C_UP}
QLAB = {"mi_opt": "MI-optimal", "uniform_y": "Uniform in y (tuned ADC)",
        "uniform_p": "Uniform in flip prob. q, calibrated"}

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 7,
    "legend.frameon": False, "savefig.dpi": 200, "figure.dpi": 100,
})

curves = pd.read_csv(os.path.join(OUT, "bler_curves.csv"))
summ = pd.read_csv(os.path.join(OUT, "summary_ebn0_at_1e-2.csv"))
for d in (curves,):
    d["llr_mode"] = d.get("llr_mode", pd.Series(dtype=str)).fillna("exact")
    d["decoder"] = d.get("decoder", pd.Series(dtype=str)).fillna("spa")
E = "ebn0_at_1e2"


def bits_key(v):
    if isinstance(v, str) and v == "inf":
        return "inf"
    v = float(v)
    return "inf" if (np.isnan(v) or np.isinf(v)) else int(v)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
e1 = curves[curves.exp == "E1"]
ax = axes[0]
for nb, lab in ((1, "Hard (1 bit)"), (2, "2 bits"), (3, "3 bits"), (4, "4 bits"), ("inf", "Continuous")):
    if nb == 1:
        g = e1[e1.method == "hard"]
    elif nb == "inf":
        g = e1[e1.method == "continuous"]
    else:
        g = e1[(e1.method == "mi_opt") & (e1.n_bits == nb)]
    g = g.sort_values("ebn0_db")
    ax.semilogy(g.ebn0_db, g.bler, "o-", color=BLUE_RAMP[nb], label=lab)
ax.axhline(1e-2, color=MUTED, lw=1, ls=":")
ax.set_xlabel("Eb/N0 (dB)")
ax.set_ylabel("Block error rate")
ax.set_title("MI-optimal quantizer, total bits per sample", loc="left", fontsize=11, color=INK)
ax.legend(loc="lower left")
ax = axes[1]
g = e1[e1.method == "continuous"].sort_values("ebn0_db")
ax.semilogy(g.ebn0_db, g.bler, "-", color=MUTED, lw=1.5, label="Continuous")
for m in ("mi_opt", "uniform_y", "uniform_p"):
    g = e1[(e1.method == m) & (e1.n_bits == 3)].sort_values("ebn0_db")
    ax.semilogy(g.ebn0_db, g.bler, "o-", color=QCOL[m], label=QLAB[m])
ax.axhline(1e-2, color=MUTED, lw=1, ls=":")
ax.set_xlabel("Eb/N0 (dB)")
ax.set_title("3 bits total, three quantizer designs", loc="left", fontsize=11, color=INK)
ax.legend(loc="lower left", fontsize=9)
ax.set_ylim(1e-4, 1.2)
save(fig, "fig1_bler_curves")

# ---------------------------------------------------------------- Fig 2
s1 = summ[summ.exp == "E1"].copy()
s1["nb"] = s1.n_bits_total.map(bits_key)
e_hard = s1.loc[s1.quantizer == "hard", E].iloc[0]
e_cont = s1.loc[s1.quantizer == "continuous", E].iloc[0]
lim_cont = ch.shannon_limit_db(0.5)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
ax = axes[0]
bits = [1, 2, 3, 4]
for m in ("mi_opt", "uniform_y", "uniform_p"):
    g = s1[(s1.quantizer == m)].sort_values("nb")
    xs = [1] + list(g.nb)
    ys = [e_hard] + list(g[E])
    lo = [s1.loc[s1.quantizer == "hard", "ci_lo"].iloc[0]] + list(g.ci_lo)
    hi = [s1.loc[s1.quantizer == "hard", "ci_hi"].iloc[0]] + list(g.ci_hi)
    ax.errorbar(xs, ys, yerr=[np.array(ys) - lo, np.array(hi) - ys], fmt="o-",
                color=QCOL[m], label=QLAB[m] + " (BP)", capsize=3)
    lims = [ch.shannon_limit_db(0.5, b, m if b > 1 else "mi_opt") for b in bits]
    ax.plot(bits, lims, "--", color=QCOL[m], lw=1.2, alpha=0.8)
ax.axhline(e_cont, color=INK, lw=1.2, ls="-")
ax.text(0.85, e_cont + 0.05, "continuous readout, BP", va="bottom", color=INK, fontsize=9)
ax.axhline(lim_cont, color=INK, lw=1.0, ls="--")
ax.text(1.25, lim_cont + 0.05, "continuous Shannon limit", va="bottom", color=INK, fontsize=9)
ax.set_xticks(bits)
ax.set_xlim(0.8, 4.2)
ax.set_xlabel("Total bits per readout sample (incl. sign)")
ax.set_ylabel("Eb/N0 (dB)")
ax.set_title("Solid: BP at BLER 1e-2.  Dashed: Shannon limit", loc="left", fontsize=11, color=INK)
ax.legend(fontsize=8.5, loc="upper right")

ax = axes[1]
for m in ("mi_opt", "uniform_y", "uniform_p"):
    g = s1[(s1.quantizer == m)].sort_values("nb")
    loss = [e_hard - e_cont] + list(g[E] - e_cont)
    ax.plot([1] + list(g.nb), loss, "o-", color=QCOL[m], label=QLAB[m])
ax.axhline(0, color=INK, lw=1)
ax.set_xticks(bits)
ax.set_xlabel("Total bits per readout sample (incl. sign)")
ax.set_ylabel("Loss vs continuous readout (dB)")
ax.set_title("Quantization loss at BLER 1e-2", loc="left", fontsize=11, color=INK)
ax.legend(fontsize=9)
save(fig, "fig2_bits_vs_ebn0")

# ---------------------------------------------------------------- Fig 3 LLR calibration
e2 = summ[summ.exp == "E2"].copy()
e2["nb"] = e2.n_bits_total.map(bits_key)


def label_row(r):
    c = r.config
    if "midpoint" in c:
        return "Bin-centre y"
    if "mm-2" in c:
        return "SNR assumed 2 dB low"
    if "mm+2" in c:
        return "SNR assumed 2 dB high"
    if "fixed_design" in c:
        return "Fixed ADC designed at 2.5 dB"
    if "x0.5" in c:
        return "LLR x 0.5"
    if "x2" in c:
        return "LLR x 2"
    return "Exact"


e2["variant"] = e2.apply(label_row, axis=1)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
for ax, nb, title in zip(axes, (3, 2, "inf"), ("3 bits, MI-optimal", "2 bits, MI-optimal", "Continuous")):
    g = e2[e2.nb == nb]
    variants = [v for v in ["Exact", "Bin-centre y", "SNR assumed 2 dB low", "SNR assumed 2 dB high",
                            "Fixed ADC designed at 2.5 dB", "LLR x 0.5", "LLR x 2"] if v in set(g.variant)]
    y = np.arange(len(variants))
    for k, (dec, col, lab) in enumerate((("spa", C_MI, "Sum-product BP"), ("nms", C_UY, "Normalized min-sum"))):
        gd = g[g.decoder == dec].set_index("variant")
        ref = gd.loc["Exact", E]
        vals = [gd.loc[v, E] - ref for v in variants]
        ax.barh(y + (k - 0.5) * 0.38, vals, height=0.36, color=col, label=lab)
    ax.set_yticks(y)
    ax.set_yticklabels(variants, fontsize=9)
    ax.invert_yaxis()
    ax.axvspan(-0.04, 0.04, color=GRID, alpha=0.7, zorder=0)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("Extra Eb/N0 vs exact LLR (dB)")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=10, bbox_to_anchor=(0.5, -0.01))
fig.text(0.99, 0.01, "grey band: +/-0.04 dB, within Monte Carlo noise", ha="right", fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(FIG, "fig3_llr_calibration.png"))
plt.close(fig)

# ---------------------------------------------------------------- Fig 4 decoders
e3 = summ[summ.exp == "E3"].copy()
e3["nb"] = e3.n_bits_total.map(bits_key)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
decs = [("spa", "Sum-product"), ("ms", "Min-sum"), ("nms", "Normalized MS (0.75)"), ("oms", "Offset MS (0.15)")]
groups = [(1, "Hard"), (3, "3 bits MI-opt"), ("inf", "Continuous")]
cols = [C_MI, C_UY, C_UP, C_VIOLET]
w = 0.2
for k, ((d, lab), col) in enumerate(zip(decs, cols)):
    vals = [e3[(e3.nb == nb) & (e3.decoder == d)][E].iloc[0] for nb, _ in groups]
    ax.plot(np.arange(3) + (k - 1.5) * w, vals, "o", ms=10, color=col, label=lab)
    for xi, v in zip(np.arange(3) + (k - 1.5) * w, vals):
        ax.text(xi, v + 0.13, f"{v:.2f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(np.arange(3))
ax.set_xticklabels([g[1] for g in groups])
ax.set_ylabel("Eb/N0 at BLER 1e-2 (dB)")
lo = np.nanmin(e3[E]) - 0.5
ax.set_ylim(max(lo, 0), np.nanmax(e3[E]) + 0.3)
ax.legend(fontsize=9, ncol=2)
ax.set_title("Decoder algorithm vs readout precision", loc="left", fontsize=11, color=INK)
save(fig, "fig4_decoders")

# ---------------------------------------------------------------- Fig 5 quantum vs classical
cl = pd.read_csv(os.path.join(OUT, "classical_soft_gain.csv"))
clm = cl[cl.quantizer.isin(["hard", "mi_opt"])].copy()
clm["nb"] = clm.n_bits_total.map(bits_key)
clm = clm[clm.nb != "inf"].sort_values("nb")
bpath = B_RATIOS
fig, ax = plt.subplots(figsize=(7.6, 4.6))
if os.path.exists(bpath):
    rb = pd.read_csv(bpath)
    ramp = {5: "#86b6ef", 7: "#5598e7", 9: "#2a78d6", 11: "#0d366b"}
    for d in (5, 7, 9, 11):
        g = rb[(rb.p == 0.03) & (rb.d == d)]
        r_h = g.loc[g.arm == "hard", "ratio_to_cont"].iloc[0]
        gm = g[g.arm.str.startswith("mi")].sort_values("reliability_bits")
        xs = [1] + list(gm.reliability_bits + 1)
        ys = [0] + list(100 * (r_h - gm.ratio_to_cont) / (r_h - 1))
        ax.plot(xs, ys, "s-", color=ramp[d], lw=1.6, ms=6, label=f"Surface code d={d} (B, p=0.03)")
    sub = "Quantum: B's distance scan, matching, 200k paired shots per cell"
else:
    sub = "Surface-code curves need the Package B ratio table"
ax.plot(clm.nb, 100 * clm.soft_gain_recovered, "o-", color=C_UY, lw=2.4, ms=8,
        label="LDPC (600,300), BP (D)")
ax.axhline(100, color=INK, lw=1)
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_ylim(-5, 108)
ax.set_xlabel("Stored bits per readout (= reliability bits + 1)")
ax.set_ylabel("Share of the soft-readout gain recovered (%)")
ax.set_title("Readout gain in the tested codes", loc="left", fontsize=11, color=INK)
ax.legend(fontsize=9, loc="lower right")
fig.text(0.99, 0.01, sub + ". Classical: Eb/N0 at BLER 1e-2.", ha="right", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(FIG, "fig5_quantum_vs_classical.png"))
plt.close(fig)

# ---------------------------------------------------------------- Fig 7 penalty vs code size
lpath = os.path.join(OUT, "length_scan.csv")
if os.path.exists(bpath) and os.path.exists(lpath):
    rb = pd.read_csv(bpath)
    ls = pd.read_csv(lpath)
    acol = {1: C_MI, 2: C_UY, 3: C_UP}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    for b in (1, 2, 3):
        for pval, mk, ls_ in ((0.03, "o", "-"), (0.025, "^", "--")):
            g = rb[(rb.p == pval) & (rb.arm == f"mi{b}")].sort_values("d")
            ax.errorbar(g.d, 100 * (g.ratio_to_cont - 1), yerr=100 * g.ratio_se, fmt=mk + ls_,
                        color=acol[b], capsize=3, lw=1.8,
                        label=f"{b} rel. bit{'s' if b > 1 else ''}, p={pval}")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks([5, 7, 9, 11])
    ax.set_xlabel("Surface code distance d")
    ax.set_ylabel("Excess logical error vs continuous (%)")
    ax.set_title("Surface code (B): excess grows with d", loc="left", fontsize=11, color=INK)
    ax.legend(fontsize=7.5, ncol=2)
    ax = axes[1]
    for b in (1, 2, 3):
        g = ls[ls.reliability_bits == b].sort_values("n")
        ax.errorbar(g.n, np.exp(g.ln_ratio), yerr=np.exp(g.ln_ratio) * g.ln_ratio_se,
                    fmt="o-", color=acol[b], capsize=3, label=f"{b} reliability bit{'s' if b > 1 else ''}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(sorted(ls.n.unique()))
    ax.set_xticklabels([str(v) for v in sorted(ls.n.unique())])
    ax.axhline(1, color=INK, lw=1)
    ax.set_xlabel("LDPC block length n (rate 1/2)")
    ax.set_ylabel("BLER(readout) / BLER(continuous), log scale")
    ax.set_title("LDPC (D): excess grows with n too", loc="left", fontsize=11, color=INK)
    ax.legend(fontsize=9)
    ax = axes[2]
    for b in (1, 2, 3):
        g = ls[ls.reliability_bits == b].sort_values("n")
        errors = np.vstack([g.equivalent_loss_db - g.equivalent_loss_db_lower_95,
                            g.equivalent_loss_db_upper_95 - g.equivalent_loss_db])
        ax.errorbar(g.n, g.equivalent_loss_db, yerr=errors, fmt="o-",
                    color=acol[b], capsize=3, label=f"{b} reliability bit{'s' if b > 1 else ''}")
    ax.set_xscale("log")
    ax.set_xticks(sorted(ls.n.unique()))
    ax.set_xticklabels([str(v) for v in sorted(ls.n.unique())])
    ax.axhline(0, color=INK, lw=1)
    ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("LDPC block length n (rate 1/2)")
    ax.set_ylabel("Equivalent SNR loss (dB)")
    ax.set_title("Equivalent SNR loss with uncertainty", loc="left", fontsize=11, color=INK)
    ax.legend(fontsize=9)
    fig.text(0.99, 0.01, "Ratio bars: one standard error. SNR-loss bars: approximate paired 95% intervals at the observed sample sizes.",
             ha="right", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(FIG, "fig7_penalty_vs_code_size.png"))
    plt.close(fig)

# ---------------------------------------------------------------- Fig 6 decomposition
panels = load_panels(ROOT, OUT)
write_json(os.path.join(OUT, "figure6-inputs.json"), {"panels": panels,
           "comparison": "Each contrast is paired within its own system; systems use different codes and noise settings."})
if panels:
    keys = [("legacy_calibration", "Calibrate legacy weights\nur2 vs uc2"),
            ("released_grid_calibration", "Calibrate full probability grid\npz2 vs pc2"),
            ("domain_and_scale", "Change domain and spacing\npc2 vs us2"),
            ("level_placement", "Adjust individual thresholds\nus2 vs mi2"),
            ("residual", "Remaining quantization loss\nmi2 vs continuous")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels) + 1.6, 4.6), sharey=True)
    y = np.arange(len(keys))
    for ax, d in zip(np.atleast_1d(axes), panels):
        title = d["title"]
        bounds = [0.0]
        for i, (k, _) in enumerate(keys):
            c = d["contrasts"][k]
            v = 100 * c["difference"]
            if c["normal_95"] is None:
                ax.plot(v, i, "D", color=MUTED, markerfacecolor="none")
                ax.text(v, i - 0.28, " unresolved", fontsize=8.5)
                bounds.append(v)
                continue
            lo, hi = (100 * c["normal_95"][0], 100 * c["normal_95"][1])
            bounds.extend([lo, hi])
            sig = lo > 0 or hi < 0
            col = C_MI if sig else MUTED
            ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o", color=col, ms=8, capsize=4, lw=2)
            ax.text(hi, i - 0.28, f" {v:+.2f}", fontsize=8.5, color=INK, va="center")
        ax.axvline(0, color=INK, lw=1)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Change in failure rate, percentage points")
        xmin, xmax = min(bounds), max(bounds)
        pad = max(0.05, (xmax - xmin) * 0.2)
        ax.set_xlim(xmin - pad, xmax + pad)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(y)
    ax0.set_yticklabels([k[1] for k in keys], fontsize=9)
    ax0.invert_yaxis()
    fig.text(0.99, 0.01, "3 stored bits. Paired 95% intervals. Blue: excludes zero. Grey: unresolved.\nTrellis uses exact ML for calibrated arms and mismatched likelihoods for rounded-weight controls.",
             ha="right", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(os.path.join(FIG, "fig6_decomposition.png"))
    plt.close(fig)

print("figures written to", FIG)
