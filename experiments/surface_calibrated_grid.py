"""Run the fixed-budget surface grid with shared readouts and resumable chunks."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import math
from multiprocessing import Pool
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

import calibrated_readout as A
from paired_stats import classify, ratio_stats
from surface_grid_validation import validate_chunk, validate_environment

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


def checked_chunk(path, d, p, chunk, arms):
    part = json.loads(path.read_text())
    validate_chunk(part, d=d, p=p, chunk=chunk,
                   arm_order=[a.name for a in arms],
                   seed=[A.ROOT_SEED, 1, d, NOISE.index(p), chunk], shots=CHUNK)
    return part


def validate_protocol(manifest):
    expected = {"distances": list(DISTANCES), "noise": list(NOISE),
                "reliability_bits": list(BITS), "chunk_size": CHUNK,
                "chunks_per_cell": CHUNKS, "shots_per_cell": CHUNK * CHUNKS,
                "final_flip": True, "seed_root": A.ROOT_SEED,
                "seed_format": "[root, 1, distance, noise_index, chunk]"}
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"Manifest {key} differs from this experiment")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_analysis_manifest(out, cells):
    paths = [Path(__file__), ROOT / "experiments/paired_stats.py",
             ROOT / "experiments/surface_grid_validation.py"]
    data = {"sampling_manifest_sha256": file_hash(out / "manifest.json"),
            "analysis_source_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in paths},
            "summary_sha256": {f"{cell_name(d, p)}.json": file_hash(out / f"{cell_name(d, p)}.json")
                               for d, p in cells},
            "python_version": platform.python_version(),
            "validation": "All chunks checked for cell, seed, arm order and valid paired counts"}
    write_json(out / "analysis_manifest.json", data)


def summarize(out, d, p, arms):
    name = cell_name(d, p)
    parts = [checked_chunk(out / "chunks" / name / f"{c:03d}.json", d, p, c, arms)
             for c in range(CHUNKS)]
    tally = A.C.merge([A.C.tally_from_json(part["paired_tally"]) for part in parts])
    names = [a.name for a in arms]
    ic = names.index("cont")
    rows = {}
    for i, arm in enumerate(arms):
        k, kc = int(tally["k"][i]), int(tally["k"][ic])
        stats = ratio_stats(tally["n"], k, kc, tally["x"][i, ic], identical=i == ic)
        ratio = stats["ratio"] if math.isfinite(stats["ratio"]) else None
        interval = ([stats["lower_95"], stats["upper_95"]]
                    if math.isfinite(stats["lower_95"]) else None)
        status = classify(stats["lower_95"], stats["upper_95"])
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
        if (first["n"] != ref["n"] or not np.array_equal(first["k"][indices], ref["k"])
                or not np.array_equal(first["x"][np.ix_(indices, indices)], ref["x"])):
            raise ValueError("Anchor replay differs from its saved paired counts")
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
                    "versions": {n: version(n) for n in ("numpy", "scipy", "pymatching", "ldpc")},
                    "python_version": platform.python_version()}
        path = out / "manifest.json"
        if path.exists():
            raise FileExistsError("Manifest exists; preserve the declared experiment and use run or summarize")
        write_json(path, manifest)
        print(f"Pilot complete; projected run {projection/60:.1f} minutes on {args.workers} workers", flush=True)
        return
    manifest = json.loads((out / "manifest.json").read_text())
    validate_protocol(manifest)
    validate_environment(manifest, {n: version(n) for n in ("numpy", "scipy", "pymatching", "ldpc")})
    if manifest.get("python_version", platform.python_version()) != platform.python_version():
        raise ValueError("Python version differs from the declared run environment")
    # Analysis can change without rerunning fixed samples. Decoder sources must still agree.
    sampling_hashes = {k: v for k, v in hashes.items() if k != "experiments/surface_calibrated_grid.py"}
    declared_sampling = {k: v for k, v in manifest["source_sha256"].items()
                         if k != "experiments/surface_calibrated_grid.py"}
    if sampling_hashes != declared_sampling or (args.action == "run" and hashes != manifest["source_sha256"]):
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
                        checked_chunk(path, d, p, chunk, arms[p])
                    else:
                        jobs.append((d, p, chunk, arms[p], False))
                completed = CHUNKS - len(jobs)
                for result in pool.imap_unordered(task, jobs, chunksize=1):
                    validate_chunk(result, d=d, p=p, chunk=result["chunk"],
                                   arm_order=[a.name for a in arms[p]],
                                   seed=[A.ROOT_SEED, 1, d, NOISE.index(p), result["chunk"]], shots=CHUNK)
                    write_json(out / "chunks" / name / f"{result['chunk']:03d}.json", result)
                    completed += 1
                    if completed % 10 == 0:
                        print(f"{name}: {completed}/{CHUNKS} chunks", flush=True)
                summarize(out, d, p, arms[p])
                print(f"{name}: saved {CHUNK*CHUNKS} paired shots", flush=True)
    else:
        for d, p in cells:
            summarize(out, d, p, arms[p])
    save_analysis_manifest(out, cells)


if __name__ == "__main__":
    main()
