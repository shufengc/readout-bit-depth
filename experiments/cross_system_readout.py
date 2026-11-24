"""Inputs for the current surface, repetition and LDPC contrast figure."""
import hashlib
import json
from pathlib import Path

import numpy as np

import repetition_analysis as R


def from_counts(names, tally, bits=2):
    t = R.C.tally_from_json(tally)
    if t["n"] <= 0:
        raise ValueError("The contrast sample must be nonempty")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate arms in contrast input")
    index = {name: j for j, name in enumerate(names)}
    def name(family):
        return family if family == "cont" else f"{family}{bits}"
    output = {}
    for key, (a, b) in R.CONTRASTS.items():
        left, right = name(a), name(b)
        # This also checks the joint binary table before computing an interval.
        R.comparison(t, index[left], index[right])
        output[key] = {"left": left, "right": right, **R.difference(t, index[left], index[right])}
    return output


def load_panels(root, ldpc_out):
    root, ldpc_out = Path(root), Path(ldpc_out)
    surface_path = root / "results/2026-11-23-surface-calibrated/surface-d7-p030.json"
    repetition_path = root / "results/repetition-calibrated-gap/raw.json"
    ldpc_path = ldpc_out / "paired_decomposition_b2_2.5dB.json"
    paths = [surface_path, repetition_path, ldpc_path]
    surface, repetition, ldpc = [json.loads(path.read_text()) for path in paths]
    if (surface["distance"], surface["rounds"], surface["p"], surface["final_flip"], surface["shots"]) != (7, 7, 0.03, True, 400000):
        raise ValueError("Surface panel requires the completed final-flip anchor")
    if surface["paired_tally"]["n"] != surface["shots"]:
        raise ValueError("Surface sample count is inconsistent")
    R.validate_raw(repetition)
    if repetition["meta"]["sigma"] != 0.6 or repetition["meta"]["final_flip"] is not True or repetition["meta"]["smoke"]:
        raise ValueError("Repetition panel requires the full sigma 0.6 final-flip run")
    cell = next(c for c in repetition["cells"] if (c["d"], c["bits"]) == (7, 2))
    if (ldpc["reliability_bits"], ldpc["stored_bits"], ldpc["decoder"], ldpc["ebn0_db"], ldpc["frames"]) != (2, 3, "spa", 2.5, 60000):
        raise ValueError("LDPC panel requires the saved two-bit BP comparison")
    # LDPC stores discordance counts per contrast, so reconstruct each interval.
    ldpc_contrasts = {}
    n = ldpc["frames"]
    for key, (a, b) in R.CONTRASTS.items():
        c = ldpc["contrasts"][key]
        left, right = f"{a}2", b if b == "cont" else f"{b}2"
        if (c["left"], c["right"]) != (left, right):
            raise ValueError("LDPC contrast has incorrect arms")
        x, y = c["left_only_fails"], c["right_only_fails"]
        if any(type(v) is not int or v < 0 for v in (x, y)) or x + y > n:
            raise ValueError("Invalid LDPC discordance counts")
        diff = (x - y) / n
        se = np.sqrt(((x + y) / n - diff**2) / n)
        ldpc_contrasts[key] = {"left": left, "right": right, "difference": diff,
                               "standard_error": float(se) if x + y else None,
                               "normal_95": [diff - R.Z95 * se, diff + R.Z95 * se] if x + y else None}
    panels = [
        {"title": "Surface d=7, p=0.03\nFinal flip, Matching, 400k shots", "decoder": "matching",
         "shots": surface["shots"], "final_flip": True,
         "contrasts": from_counts(surface["arm_order"], surface["paired_tally"])},
        {"title": "Repetition d=7, p=0.06, sigma=0.6\nFinal flip, trellis, 200k shots", "decoder": "trellis",
         "shots": cell["tally"]["n"], "final_flip": True,
         "contrasts": R.contrasts(cell, "trellis")},
        {"title": "LDPC n=600, k=300, BP, 2.5 dB\n60k frames", "decoder": "belief_propagation",
         "shots": ldpc["frames"], "contrasts": ldpc_contrasts},
    ]
    for panel, path in zip(panels, paths):
        panel["source"] = str(path.relative_to(root)) if path.is_relative_to(root) else path.name
        panel["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        panel["stored_bits"] = 3
    return panels
