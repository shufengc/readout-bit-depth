"""Run the fixed-budget surface grid with shared readouts and resumable chunks."""

import argparse
from dataclasses import asdict
from functools import partial
import hashlib
from importlib.metadata import version
import json
from multiprocessing import Pool
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

import calibrated_readout as A

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results/2026-11-23-surface-calibrated"
DISTANCES = (5, 7, 9)
NOISE = (0.025, 0.030, 0.035)
BITS = (2, 3)
CHUNK = 4000
CHUNKS = 100


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def readouts(p):
    sigma = A.C.sigma_for_flip(p)
    names = ["hard", "cont"] + [f"{family}{b}" for b in BITS for family in A.FAMILIES]
    return [A.build_readout(sigma, name) for name in names]


def task(job):
    d, p, chunk, arms, pilot = job
    prefix = [20261123, 99, d, NOISE.index(p)] if pilot else [A.ROOT_SEED, 1, d, NOISE.index(p)]
    seed = prefix + [chunk]
    started = perf_counter()
    arguments = ("surface", "matching", d, p, A.C.sigma_for_flip(p), CHUNK, seed, arms)
    failures = A.decode_chunk(arguments, final_flip=True)
    return {"distance": d, "p": p, "chunk": chunk, "seed": seed,
            "arm_order": [a.name for a in arms],
            "paired_tally": A.C.tally_to_json(A.C.tally(failures)),
            "seconds": perf_counter() - started}


def cell_name(d, p):
    return f"surface-d{d}-p{round(1000*p):03d}"


def summarize(out, d, p, arms):
    name = cell_name(d, p)
    parts = [json.loads((out / "chunks" / name / f"{c:03d}.json").read_text()) for c in range(CHUNKS)]
    tally = A.C.merge([A.C.tally_from_json(part["paired_tally"]) for part in parts])
    names = [a.name for a in arms]
    ic = names.index("cont")
    rows = {}
    for i, arm in enumerate(arms):
        k, kc = int(tally["k"][i]), int(tally["k"][ic])
        ratio, interval = None, None
        if k and kc:
            ratio = k / kc
            half = A.Z95 * np.sqrt(tally["x"][i, ic] / (k * kc))
            interval = [ratio * np.exp(-half), ratio * np.exp(half)]
        status = "unresolved" if interval is None else (
            "within" if interval[1] <= 1.05 else "beyond" if interval[0] > 1.05 else "unresolved")
        rows[arm.name] = {**asdict(arm), "stored_bits": arm.stored_bits, "levels": arm.levels,
                          "failures": k, "logical_error_rate": k / tally["n"],
                          "wilson_95": A.wilson_interval(k, tally["n"]),
                          "ratio_to_cont": ratio, "ratio_to_cont_95": interval,
                          "classification_1p05": status}
    contrasts = {}
    for b in BITS:
        contrasts[str(b)] = {}
        for label, left, right in [
            ("legacy_calibration", f"ur{b}", f"uc{b}"),
            ("released_grid_calibration", f"pz{b}", f"pc{b}"),
            ("domain_and_scale", f"pc{b}", f"us{b}"),
            ("level_placement", f"us{b}", f"mi{b}"),
            ("residual", f"mi{b}", "cont"),
        ]:
            contrasts[str(b)][label] = {"left": left, "right": right,
                                      **A.paired_difference(tally, names.index(left), names.index(right))}
    result = {"distance": d, "p": p, "sigma": A.C.sigma_for_flip(p), "rounds": d,
              "final_flip": True, "shots": tally["n"], "arm_order": names, "arms": rows,
              "contrasts": contrasts, "paired_tally": A.C.tally_to_json(tally)}
    if d == 7 and p == 0.03:
        reference = json.loads((ROOT / "results/member-a/surface-d7-p030-b2-final-flip.json").read_text())
        first = A.C.merge([A.C.tally_from_json(part["paired_tally"]) for part in parts[:30]])
        indices = [names.index(n) for n in reference["arm_order"]]
        ref = A.C.tally_from_json(reference["paired_tally"])
        assert first["n"] == ref["n"]
        assert np.array_equal(first["k"][indices], ref["k"])
        assert np.array_equal(first["x"][np.ix_(indices, indices)], ref["x"])
        result["anchor_replay_120000"] = "identical counts and paired discordance"
    write_json(out / f"{name}.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot", "run", "summarize"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    out = args.out
    arms = {p: readouts(p) for p in NOISE}
    source_paths = [Path(__file__), ROOT / "experiments/calibrated_readout.py",
                    ROOT / "feasibility/readout-bit-depth/common.py",
                    ROOT / "feasibility/readout-bit-depth/readout_quantization.py"]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    if args.action == "pilot":
        with Pool(min(args.workers, 3)) as pool:
            timings = pool.map(task, [(d, 0.03, 0, arms[0.03], True) for d in DISTANCES])
        projection = sum(t["seconds"] for t in timings) * len(NOISE) * CHUNKS / args.workers
        manifest = {"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    "source_sha256": hashes, "distances": DISTANCES, "noise": NOISE,
                    "reliability_bits": BITS, "chunk_size": CHUNK, "chunks_per_cell": CHUNKS,
                    "shots_per_cell": CHUNK * CHUNKS, "workers": args.workers, "final_flip": True,
                    "seed_root": A.ROOT_SEED, "seed_format": "[root, 1, distance, noise_index, chunk]",
                    "pilot": timings, "projected_wall_seconds": projection,
                    "versions": {n: version(n) for n in ("numpy", "scipy", "pymatching", "ldpc")}}
        path = out / "manifest.json"
        if path.exists():
            raise FileExistsError("Manifest exists; preserve the declared experiment and use run or summarize")
        write_json(path, manifest)
        print(f"Pilot complete; projected run {projection/60:.1f} minutes on {args.workers} workers", flush=True)
        return
    manifest = json.loads((out / "manifest.json").read_text())
    if hashes != manifest["source_sha256"]:
        raise ValueError("Sampling source changed after the pilot")
    if args.workers != manifest["workers"]:
        raise ValueError("Use the declared worker count")
    cells = [(7, 0.03)] + [(d, p) for d in DISTANCES for p in NOISE if (d, p) != (7, 0.03)]
    if args.action == "run":
        with Pool(args.workers) as pool:
            for d, p in cells:
                name = cell_name(d, p)
                jobs = []
                for chunk in range(CHUNKS):
                    path = out / "chunks" / name / f"{chunk:03d}.json"
                    if path.exists():
                        saved = json.loads(path.read_text())
                        assert saved["seed"] == [A.ROOT_SEED, 1, d, NOISE.index(p), chunk]
                        assert saved["arm_order"] == [a.name for a in arms[p]]
                        assert saved["paired_tally"]["n"] == CHUNK
                    else:
                        jobs.append((d, p, chunk, arms[p], False))
                completed = CHUNKS - len(jobs)
                for result in pool.imap_unordered(task, jobs, chunksize=1):
                    write_json(out / "chunks" / name / f"{result['chunk']:03d}.json", result)
                    completed += 1
                    if completed % 10 == 0:
                        print(f"{name}: {completed}/{CHUNKS} chunks", flush=True)
                summarize(out, d, p, arms[p])
                print(f"{name}: saved {CHUNK*CHUNKS} paired shots", flush=True)
    else:
        for d, p in cells:
            summarize(out, d, p, arms[p])


if __name__ == "__main__":
    main()
