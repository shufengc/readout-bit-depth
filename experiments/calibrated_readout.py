"""Run a paired equal-storage comparison on one Gaussian memory setting."""

import argparse
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
import json
from multiprocessing import Pool
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "feasibility" / "readout-bit-depth"))
import common as C
from readout_quantization import build_readout

ROOT_SEED = 20261110
SURFACE_NOISE = (0.025, 0.030, 0.035)
REPETITION_NOISE = (0.5, 0.6, 0.7)
FAMILIES = ("ur", "uc", "pg", "pz", "pc", "us", "mi")
Z95 = 1.959963984540054


def decode_chunk(args, *, final_flip=False):
    code, decoder, d, p, sigma, shots, seed, arms = args
    HZ, logical = C.planar_code(d)[1:3] if code == "surface" else C.repetition_memory_code(d)
    _, y, final, detector, truth = C.sample(
        np.random.default_rng(seed), HZ, logical, d, p, sigma, shots, final_flip=final_flip,
    )
    if decoder == "matching":
        H, F = C.spacetime(HZ, logical, d, final_flip=final_flip)
        data_weight = np.log((1 - p) / p)

    failures = np.empty((shots, len(arms)), dtype=bool)
    for j, arm in enumerate(arms):
        if decoder == "ml":
            llr = arm.signed_llr(y)
            batch = max(16, (1 << 15) >> d)
            prediction = C.trellis_ml(d, p, llr, final, chunk=batch, final_flip=final_flip) > 0
        elif arm.name == "hard":
            checks, qubits = HZ.shape
            matching = C.matching_fixed(H, F, data_weight, arm.weights[0], d, qubits, checks)
            prediction = matching.decode_batch(detector)[:, 0]
        else:
            weights = np.abs(arm.signed_llr(y)).reshape(shots, -1)
            prediction = C.matching_per_shot(H, F, data_weight, weights, detector)
        failures[:, j] = prediction != truth
    return failures


def paired_difference(tally, i, j):
    diff, se = C.diff(tally, i, j)
    delta = int(tally["k"][i] - tally["k"][j])
    discordant = int(tally["x"][i, j])
    return {"difference": diff, "standard_error": se,
            "left_only_fails": (discordant + delta) // 2, "right_only_fails": (discordant - delta) // 2,
            "normal_95": [diff - Z95 * se, diff + Z95 * se] if discordant else None}


def wilson_interval(k, n):
    p = k / n
    scale = 1 + Z95**2 / n
    center = (p + Z95**2 / (2 * n)) / scale
    radius = Z95 * np.sqrt(p * (1 - p) / n + Z95**2 / (4 * n**2)) / scale
    return [max(0.0, center - radius), min(1.0, center + radius)]


def summarize(parts, arms, bits):
    tally = C.merge([C.tally(part) for part in parts])
    n = tally["n"]
    names = [arm.name for arm in arms]
    index = {name: j for j, name in enumerate(names)}
    continuous_fails = int(tally["k"][index["cont"]])
    rows = {}
    for j, arm in enumerate(arms):
        k = int(tally["k"][j])
        ratio = k / continuous_fails if continuous_fails else None
        ratio_95 = None
        if k and continuous_fails:
            half_width = Z95 * np.sqrt(tally["x"][j, index["cont"]] / (k * continuous_fails))
            ratio_95 = [ratio * np.exp(-half_width), ratio * np.exp(half_width)]
        rows[arm.name] = {
            **asdict(arm), "stored_bits": arm.stored_bits, "levels": arm.levels, "failures": k,
            "logical_error_rate": k / n, "wilson_95": wilson_interval(k, n),
            "ratio_to_cont": ratio, "ratio_to_cont_95": ratio_95,
            "vs_cont": paired_difference(tally, j, index["cont"]),
        }

    pairs = {"legacy_calibration": ("ur", "uc"), "released_grid_calibration": ("pz", "pc"),
             "domain_and_scale": ("pc", "us"), "level_placement": ("us", "mi")}
    contrasts = {
        name: {"left": f"{left}{bits}", "right": f"{right}{bits}",
               **paired_difference(tally, index[f"{left}{bits}"], index[f"{right}{bits}"])}
        for name, (left, right) in pairs.items()
    }
    contrasts["residual"] = {"left": f"mi{bits}", "right": "cont",
                             **paired_difference(tally, index[f"mi{bits}"], index["cont"])}
    return {"arms": rows, "contrasts": contrasts, "arm_order": names,
            "paired_tally": C.tally_to_json(tally)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", choices=("surface", "repetition"), default="surface")
    parser.add_argument("--decoder", choices=("matching", "ml"), default="matching")
    parser.add_argument("--distance", type=int, choices=(5, 7, 9), default=7)
    parser.add_argument("--noise", type=float, help="Surface data p or repetition readout sigma")
    parser.add_argument("--bits", type=int, choices=range(1, 5), default=2, help="Reliability bits")
    parser.add_argument("--final-flip", action="store_true",
                        help="Add one data-flip layer before the perfect final syndrome")
    parser.add_argument("--chunks", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True, help="Output JSON file")
    args = parser.parse_args()
    if args.chunks < 1 or args.workers < 1:
        parser.error("--chunks and --workers must be positive")
    if args.code == "surface" and args.decoder == "ml":
        parser.error("Exact trellis decoding is available for repetition only")
    if args.code == "surface":
        noise_options, default_noise, code_id, chunk_size = SURFACE_NOISE, 0.030, 1, 4000
    else:
        noise_options, default_noise, code_id, chunk_size = REPETITION_NOISE, 0.6, 2, 20000
    noise = default_noise if args.noise is None else args.noise
    if noise not in noise_options:
        parser.error(f"--noise for {args.code} must be one of {noise_options}")
    p, sigma = (noise, C.sigma_for_flip(noise)) if code_id == 1 else (0.06, noise)
    seed_prefix = [ROOT_SEED, code_id, args.distance, noise_options.index(noise)]
    names = ["hard", "cont"] + [f"{family}{args.bits}" for family in FAMILIES]
    started = perf_counter()
    print(f"Building {len(names)} readout tables at sigma={sigma:.6g}", flush=True)
    arms = [build_readout(sigma, name) for name in names]
    tasks = [(args.code, args.decoder, args.distance, p, sigma, chunk_size, seed_prefix + [c], arms)
             for c in range(args.chunks)]
    workers = min(args.workers, args.chunks)
    decode = partial(decode_chunk, final_flip=args.final_flip)
    print(f"Decoding {args.chunks * chunk_size} paired shots on {workers} worker(s) "
          f"with final_flip={args.final_flip}", flush=True)
    if workers == 1:
        parts = list(map(decode, tasks))
    else:
        with Pool(workers) as pool:
            parts = []
            for part in pool.imap(decode, tasks, chunksize=1):
                parts.append(part)
                if len(parts) % 5 == 0 or len(parts) == len(tasks):
                    print(f"Decoded {len(parts)}/{len(tasks)} chunks", flush=True)
    result = {
        "code": args.code, "decoder": args.decoder, "distance": args.distance, "rounds": args.distance,
        "final_flip": args.final_flip, "p": p, "sigma": sigma, "reliability_bits": args.bits,
        "chunks": args.chunks, "chunk_size": chunk_size, "seed_prefix": seed_prefix,
        "workers": workers, "seconds": perf_counter() - started,
        "versions": {package: version(package) for package in ("numpy", "scipy", "pymatching", "ldpc")},
        "python": sys.version.split()[0], **summarize(parts, arms, args.bits),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{args.code}, d={args.distance}, {args.decoder}, "
          f"{result['paired_tally']['n']} paired shots: {args.out}")
    for name, row in result["arms"].items():
        print(f"{name:>4}  {row['failures']:>6} failures  P_L={row['logical_error_rate']:.5f}")


if __name__ == "__main__":
    main()
