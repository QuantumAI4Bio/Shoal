"""Run paired CUDA and OpenCL screening trials on the same NVIDIA GPU."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import sys
from time import perf_counter

import numpy as np


def score(pose):
    """Read the native Shoal affinity from the first output pose."""
    with pose.open() as stream:
        for line in stream:
            if line.startswith("REMARK VINA RESULT:"):
                return float(line.split()[3])
    raise ValueError(f"Missing score in {pose}")


def trial(root, args, index, backend, gpu_index):
    """Time the full CLI path and sample total GPU utilization and memory."""
    root.mkdir()
    poses = root / "poses"
    cmd = [
        sys.executable, "-m", "shoal", "--backend", backend, "--device", args.device,
        "--warp-reduce", "--receptor", str(args.receptor), "--config", str(args.config),
        "--ligand-index", str(index), "--out-dir", str(poses), "--num-modes", "1",
        "--starts", str(args.starts), "--steps", str(args.steps), "--seed", "42",
        "--batch", str(args.batch), "--workers", str(args.workers),
    ]
    if args.staged:
        cmd.append("--staged")
    if args.opencl_shared_maps and backend == "opencl":
        cmd.append("--share-receptor-maps")
    else:
        cmd.append("--no-share-receptor-maps")
    trace = root / "gpu.csv"
    with trace.open("w") as stats, (root / "dock.log").open("w", encoding="utf-8") as log:
        monitor = subprocess.Popen([
            "nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,clocks.sm",
            "--format=csv,noheader,nounits", "--loop-ms=250", f"--id={gpu_index}",
        ], stdout=stats, stderr=subprocess.DEVNULL)
        try:
            start = perf_counter()
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
            seconds = perf_counter() - start
        finally:
            monitor.terminate()
            monitor.wait()
    if result.returncode:
        tail = (root / "dock.log").read_text(encoding="utf-8", errors="replace").splitlines()
        raise RuntimeError("\n".join(tail[-15:]))
    outputs = {path.stem: score(path) for path in poses.glob("*.pdbqt")}
    with trace.open() as handle:
        readings = [
            tuple(map(int, row)) for row in csv.reader(handle, skipinitialspace=True)
            if len(row) == 4 and all(re.fullmatch(r"\d+", v.strip()) for v in row)
        ]
    metrics = {
        "backend": backend, "seconds": seconds, "poses": len(outputs),
        "ligands_per_second": len(outputs) / seconds,
        "peak_vram_mib": max((r[1] for r in readings), default=None),
        "mean_gpu_util_percent": mean(r[0] for r in readings) if readings else None,
        "mean_sm_clock_mhz": mean(r[3] for r in readings) if readings else None,
        "max_temperature_c": max((r[2] for r in readings), default=None),
        "gpu_samples": len(readings),
    }
    return metrics, outputs


def compare_scores(scores):
    """Compare reported affinities per ligand across both implementations."""
    names = set(scores["opencl"]) & set(scores["cuda"])
    if names != set(scores["opencl"]) or names != set(scores["cuda"]):
        raise ValueError("The backends returned different sets of ligands")
    differences = np.array([scores["cuda"][name] - scores["opencl"][name]
                            for name in sorted(names)])
    return {
        "matched": len(names), "median_cuda_minus_opencl": float(np.median(differences)),
        "mean_cuda_minus_opencl": float(np.mean(differences)),
        "median_absolute_difference": float(np.median(np.abs(differences))),
        "p90_absolute_difference": float(np.quantile(np.abs(differences), .90)),
        "equal_to_0_001_kcal_mol": int(np.sum(differences == 0)),
    }


def main():
    """Run interleaved trials with a fixed ligand index and search settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ligands", type=Path, required=True)
    parser.add_argument("--receptor", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="4090", help="unique substring of the NVIDIA GPU name")
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--starts", type=int, default=512)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--opencl-shared-maps", action="store_true",
                        help="use shared maps for a separate OpenCL sensitivity check")
    args = parser.parse_args()
    if min(args.count, args.repeats, args.workers, args.batch, args.starts, args.steps) < 1:
        parser.error("counts and search parameters must be positive")
    if not args.receptor.is_file() or not args.config.is_file():
        parser.error("--receptor and --config must point to existing files")
    devices = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name",
                                      "--format=csv,noheader"], text=True)
    matches = [(index, name) for index, name in csv.reader(devices.splitlines(), skipinitialspace=True)
               if args.device.casefold() in name.casefold()]
    if len(matches) != 1:
        parser.error("--device must identify exactly one NVIDIA GPU by name")
    gpu_index, args.device = matches[0]
    ligands = sorted(args.ligands.glob("*.pdbqt"))[:args.count]
    if len(ligands) != args.count:
        parser.error(f"expected {args.count} prepared ligands, found {len(ligands)}")
    args.output.mkdir(parents=True)
    index = args.output / "ligands.txt"
    index.write_text("".join(str(path.resolve()) + "\n" for path in ligands), encoding="utf-8")
    data = {"configuration": vars(args).copy(), "trials": [], "pairs": []}
    data["configuration"]["cuda_poses_per_block"] = int(
        os.environ.get("SHOAL_CUDA_POSES_PER_BLOCK", "2"))
    results = args.output / "results.json"
    for i in range(args.repeats):
        order = ("opencl", "cuda") if i % 2 == 0 else ("cuda", "opencl")
        scores = {}
        for backend in order:
            metrics, scores[backend] = trial(
                args.output / f"{i + 1}-{backend}", args, index, backend, gpu_index,
            )
            if metrics["poses"] != args.count:
                raise RuntimeError(f"{backend} returned {metrics['poses']} of {args.count} poses")
            print(f"Pair {i + 1} {backend:6s} {metrics['seconds']:7.2f} s "
                  f"{metrics['ligands_per_second']:7.2f} ligands/s "
                  f"peak {metrics['peak_vram_mib']} MiB", flush=True)
            data["trials"].append(metrics | {"pair": i + 1})
            results.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
        data["pairs"].append(compare_scores(scores))
        results.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    data["median_ligands_per_second"] = {
        backend: median(row["ligands_per_second"] for row in data["trials"]
                        if row["backend"] == backend)
        for backend in ("opencl", "cuda")
    }
    results.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    print(results)


if __name__ == "__main__":
    main()
