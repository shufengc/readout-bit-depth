"""Validated paired analysis of the calibrated repetition experiment."""
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "feasibility" / "readout-bit-depth"))
import common as C
from readout_quantization import build_readout
from paired_stats import Z95, classify, ratio_stats

FAMILIES = ("ur", "uc", "pg", "pz", "pc", "us", "mi")
CALIBRATED = ("hard", "cont", "uc", "pc", "us", "mi")
CONTRASTS = {"legacy_calibration": ("ur", "uc"),
             "released_grid_calibration": ("pz", "pc"),
             "domain_and_scale": ("pc", "us"), "level_placement": ("us", "mi"),
             "residual": ("mi", "cont")}


def arm_names(bits):
    return ["hard", "cont"] + [f"{name}{bits}" for name in FAMILIES]


def validate_raw(raw):
    meta = raw["meta"]
    if meta["model"] != "repetition memory, T = d noisy rounds; both decoders on the same shots":
        raise ValueError("Unexpected memory model")
    if meta["arm_order"] != "ML columns, then matching columns, for hard, cont, ur, uc, pg, pz, pc, us, mi":
        raise ValueError("Unexpected decoder block order")
    if meta["sigma"] not in (0.5, 0.6, 0.7) or meta["p"] != 0.06 or meta["seed"] != 20261110:
        raise ValueError("Unexpected channel or seed")
    if type(meta["final_flip"]) is not bool or type(meta["smoke"]) is not bool:
        raise ValueError("Round and smoke flags must be booleans")
    if meta["chunk"] != 20000 or meta["chunks"] != (1 if meta["smoke"] else 10):
        raise ValueError("Sample budget differs from the declared protocol")
    cells = raw["cells"]
    expected = {(d, b) for d in (5, 7, 9) for b in (1, 2, 3)}
    if len(cells) != 9 or {(c["d"], c["bits"]) for c in cells} != expected:
        raise ValueError("Grid contains missing, duplicate or unexpected cells")
    baselines = {}
    for cell in cells:
        if cell["arms"] != arm_names(cell["bits"]):
            raise ValueError("Arm order differs from the declared experiment")
        t = cell["tally"]
        n = meta["chunk"] * meta["chunks"]
        if type(t["n"]) is not int or t["n"] != n:
            raise ValueError("Cell sample count differs from the declared budget")
        k, x = np.asarray(t["k"]), np.asarray(t["x"])
        if k.shape != (18,) or x.shape != (18, 18):
            raise ValueError("Tally shape differs from the arm order")
        if not np.all(np.isfinite(k)) or not np.all(np.isfinite(x)):
            raise ValueError("Counts must be finite integers")
        if not np.all(k == np.floor(k)) or not np.all(x == np.floor(x)):
            raise ValueError("Counts must be integers")
        if not np.array_equal(x, x.T) or np.any(np.diag(x)):
            raise ValueError("Discordance matrix must be symmetric with zero diagonal")
        for i in range(18):
            for j in range(18):
                ratio_stats(n, k[i], k[j], x[i, j], identical=i == j)
        for middle in range(18):
            if np.any(x > x[:, middle, None] + x[None, middle, :]):
                raise ValueError("Discordance counts violate a triangle inequality")
        idx = [0, 1, 9, 10]
        base = (k[idx].tolist(), x[np.ix_(idx, idx)].tolist())
        if cell["d"] in baselines and base != baselines[cell["d"]]:
            raise ValueError("Repeated baseline counts differ across bit depths")
        baselines[cell["d"]] = base


def difference(t, i, j):
    value, se = C.diff(t, i, j)
    resolved_variance = i == j or t["x"][i, j] > 0
    return {"difference": value, "standard_error": se if resolved_variance else None,
            "normal_95": [value - Z95 * se, value + Z95 * se] if resolved_variance else None,
            "discordant": int(t["x"][i, j])}


def comparison(t, i, j):
    result = ratio_stats(t["n"], t["k"][i], t["k"][j], t["x"][i, j], identical=i == j)
    decision = classify(result["lower_95"], result["upper_95"])
    return {**result, "target_1p05": decision, **difference(t, i, j)}


def loss_decomposition(t, quantized, matching, continuous):
    readout = difference(t, quantized, continuous)
    decoder = difference(t, matching, quantized)
    total = difference(t, matching, continuous)
    k = t["k"] / t["n"]
    left = {quantized: 1.0, continuous: -1.0} if quantized != continuous else {}
    right = {matching: 1.0, quantized: -1.0}
    covariance = sum(a * b * (C.second_moment(t, i, j) - k[i] * k[j])
                     for i, a in left.items() for j, b in right.items()) / t["n"]
    return {"readout": readout, "decoder": decoder, "total": total,
            "readout_decoder_covariance": float(covariance)}


def cell_rows(cell):
    t = C.tally_from_json(cell["tally"])
    rows = {}
    for j, name in enumerate(cell["arms"]):
        family = name.rstrip("0123456789")
        calibrated = family in CALIBRATED
        p_t, se_t = C.rate(t, j)
        p_m, se_m = C.rate(t, 9 + j)
        decoder = comparison(t, 9 + j, j)
        rows[name] = {
            "family": family, "calibrated": calibrated,
            "trellis_model": "true_channel_ml" if calibrated else "mismatched_likelihood",
            "p_trellis": p_t, "se_trellis": se_t, "p_mw": p_m, "se_mw": se_m,
            "algo_diff": decoder["difference"], "algo_se": decoder["standard_error"],
            "algo_ratio": decoder["ratio"], "algo_ratio_se": decoder["se"],
            "algo_ratio_95": [decoder["lower_95"], decoder["upper_95"]],
            "ln_algo_ratio": float(np.log(decoder["ratio"])) if decoder["ratio"] > 0 else np.nan,
            "ln_algo_ratio_se": decoder["log_se"],
            "decoder_comparison": decoder,
            "readout_trellis": comparison(t, j, 1),
            "readout_matching": comparison(t, 9 + j, 10),
            "decomposition": loss_decomposition(t, j, 9 + j, 1) if calibrated else None,
        }
    return rows


def contrasts(cell, decoder):
    t = C.tally_from_json(cell["tally"])
    offset = {"trellis": 0, "matching": 9}[decoder]
    index = {name: i + offset for i, name in enumerate(cell["arms"])}
    def name(family):
        return family if family == "cont" else f"{family}{cell['bits']}"
    return {key: {"left": name(a), "right": name(b), **difference(t, index[name(a)], index[name(b)])}
            for key, (a, b) in CONTRASTS.items()}


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def write_json(path, data):
    Path(path).write_text(json.dumps(clean(data), indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(clean(rows))


def write_exports(raw, summary, out):
    out = Path(out)
    arm_rows, loss_rows, contrast_rows = [], [], []
    for cell, analyzed in zip(raw["cells"], summary["cells"]):
        base = {"sigma": raw["meta"]["sigma"], "d": cell["d"], "reliability_bits": cell["bits"],
                "shots": cell["tally"]["n"], "final_flip": raw["meta"]["final_flip"]}
        for name, row in analyzed["arms"].items():
            arm = {**base, "arm": name, "trellis_model": row["trellis_model"],
                   "p_trellis": row["p_trellis"], "p_matching": row["p_mw"]}
            for label in ("readout_trellis", "readout_matching", "decoder_comparison"):
                for key in ("ratio", "lower_95", "upper_95", "target_1p05"):
                    arm[label + "_" + key] = row[label][key]
            arm_rows.append(arm)
            if row["decomposition"] is not None:
                loss = {**base, "arm": name}
                for label in ("readout", "decoder", "total"):
                    stat = row["decomposition"][label]
                    ci = stat["normal_95"] or [None, None]
                    loss.update({label + "_difference": stat["difference"], label + "_se": stat["standard_error"],
                                 label + "_lower_95": ci[0], label + "_upper_95": ci[1]})
                loss["readout_decoder_covariance"] = row["decomposition"]["readout_decoder_covariance"]
                loss_rows.append(loss)
        for decoder in ("trellis", "matching"):
            for key, stat in contrasts(cell, decoder).items():
                ci = stat["normal_95"] or [None, None]
                contrast_rows.append({**base, "decoder": decoder, "contrast": key,
                                      "left": stat["left"], "right": stat["right"],
                                      "difference": stat["difference"], "lower_95": ci[0], "upper_95": ci[1]})
    write_csv(out / "arms.csv", arm_rows)
    write_csv(out / "decomposition.csv", loss_rows)
    write_csv(out / "contrasts.csv", contrast_rows)
    tables = {name: {**asdict(build_readout(raw["meta"]["sigma"], name)),
                     "stored_bits": build_readout(raw["meta"]["sigma"], name).stored_bits}
              for bits in (1, 2, 3) for name in arm_names(bits)}
    write_json(out / "readout-tables.json", tables)


def write_manifest(out):
    out = Path(out)
    sources = ["experiments/repetition_calibrated_gap.py", "experiments/repetition_analysis.py",
               "experiments/paired_stats.py", "feasibility/readout-bit-depth/common.py",
               "feasibility/readout-bit-depth/readout_quantization.py"]
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(out / "analysis_manifest.json", {
        "schema_version": 1, "source_sha256": {name: digest(ROOT / name) for name in sources},
        "raw_sha256": digest(out / "raw.json"),
        "output_sha256": {name: digest(out / name) for name in
                          ["summary.json", "summary.txt", "arms.csv", "contrasts.csv", "decomposition.csv",
                           "readout-tables.json", "figure.png", "decomposition.png"]},
        "intervals": "pointwise paired 95 percent; missing uncertainty stays unresolved",
        "analysis_versions": {"python": sys.version.split()[0], "numpy": np.__version__},
        "readout_tables_origin": "Reconstructed from the shared source during analysis; the original run stored counts and sampling metadata.",
        "sampling_provenance": "Sampling metadata are retained in raw.json; hashes here describe the analysis source.",
        "baseline_reuse": "Hard and continuous samples repeat across bit depths and must not be pooled."})


def draw_decomposition(summary, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, d in zip(axes, (5, 7, 9)):
        cells = sorted([c for c in summary["cells"] if c["d"] == d], key=lambda c: c["bits"])
        for key, color, label in [("readout", "#2a78d6", "Readout loss"), ("decoder", "#dd7f28", "Decoder loss"),
                                   ("total", "#222222", "Total excess")]:
            stats = [c["arms"][f"mi{c['bits']}"]["decomposition"][key] for c in cells]
            values = np.array([s["difference"] * 100 for s in stats])
            errors = np.array([Z95 * s["standard_error"] * 100 if s["standard_error"] is not None else np.nan for s in stats])
            ax.errorbar([c["bits"] for c in cells], values, yerr=errors, fmt="o-", color=color, label=label, capsize=3)
        ax.axhline(0, color="#888888", lw=0.8)
        ax.set_title(f"Code distance d = {d}")
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("MI-optimal reliability bits, plus sign")
    axes[0].set_ylabel("Excess logical error, percentage points")
    axes[-1].legend(frameon=False)
    fig.suptitle(f"Loss relative to continuous ML, sigma = {summary['meta']['sigma']}")
    fig.text(0.5, 0.01, "Paired 95% intervals. Total uncertainty includes covariance between both loss terms.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(Path(out) / "decomposition.png", dpi=150)
    plt.close(fig)
