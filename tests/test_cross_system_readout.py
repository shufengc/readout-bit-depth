"""Current round conventions and contrast counts in the cross-system figure."""
import json
from pathlib import Path
import shutil
import sys

import pytest
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from cross_system_readout import load_panels

LDPC = "results/2026-11-23-ldpc-classical"
INPUTS = ["results/2026-11-23-surface-calibrated/surface-d7-p030.json",
          "results/repetition-calibrated-gap/raw.json",
          LDPC + "/paired_decomposition_b2_2.5dB.json"]


def test_current_panels_match_paired_counts():
    surface, repetition, ldpc = load_panels(ROOT, ROOT / LDPC)
    assert surface["shots"] == 400000 and surface["final_flip"]
    assert repetition["shots"] == 200000 and repetition["final_flip"]
    assert repetition["decoder"] == "trellis"
    assert surface["contrasts"]["level_placement"]["normal_95"][1] < 0
    raw = json.loads((ROOT / INPUTS[1]).read_text())
    cell = next(c for c in raw["cells"] if (c["d"], c["bits"]) == (7, 2))
    names, k = cell["arms"], cell["tally"]["k"]
    expected = (k[names.index("ur2")] - k[names.index("uc2")]) / 200000
    assert repetition["contrasts"]["legacy_calibration"]["difference"] == expected
    saved = json.loads((ROOT / INPUTS[2]).read_text())
    for key, c in saved["contrasts"].items():
        # The source uses rounded 1.96; the shared exporter uses the exact normal quantile.
        radius = norm.ppf(0.975) * c["standard_error"]
        assert ldpc["contrasts"][key]["normal_95"] == pytest.approx([c["difference"] - radius, c["difference"] + radius])


@pytest.mark.parametrize("corruption", ["missing", "old_round", "wrong_bits", "wrong_arm"])
def test_figure_rejects_stale_or_misidentified_inputs(tmp_path, corruption):
    for source in INPUTS:
        dest = tmp_path / source
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, dest)
    if corruption == "missing":
        (tmp_path / INPUTS[1]).unlink()
        with pytest.raises(FileNotFoundError):
            load_panels(tmp_path, tmp_path / LDPC)
        return
    path = tmp_path / INPUTS[1 if corruption == "old_round" else 2]
    data = json.loads(path.read_text())
    if corruption == "old_round":
        data["meta"]["final_flip"] = False
    elif corruption == "wrong_bits":
        data["reliability_bits"] = 3
    else:
        data["contrasts"]["residual"]["left"] = "mi1"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_panels(tmp_path, tmp_path / LDPC)
