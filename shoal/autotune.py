"""Measure the batch settings of an explicitly requested ligand-screen pilot."""

from argparse import Namespace
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import pyopencl as cl

from . import __version__
from .cli import _dispatch, _ligand_paths, _log, _worker_shards
from .engine import _device
from .output import open_output


def add_options(parser):
    """Add calibration options to the opt-in CLI parser."""
    group = parser.add_argument_group("Batch calibration")
    group.add_argument("--sample-size", type=int, default=1024,
                       help="maximum ligands sampled per trial (default: %(default)s)")
    group.add_argument("--worker-counts", type=int, nargs="+", default=(1, 4, 7, 10, 12),
                       help="candidate concurrent process counts (default: 1 4 7 10 12)")
    group.add_argument("--batch-sizes", type=int, nargs="+", default=(8, 16, 32),
                       help="candidate ligands per batch (default: 8 16 32)")
    group.add_argument("--report", type=Path, help="optional path for a new JSON tuning report")
    parser.set_defaults(auto_stage=False, overwrite=False, quiet=True)


def _trial(args, center, size, ligands, search, num_modes, gnina, workers, batch):
    """Time worker setup, docking and pose output with a disposable output directory."""
    trial_args = Namespace(**(vars(args) | {"workers": workers, "batch": batch}))
    with TemporaryDirectory(prefix="shoal-tune-") as folder:
        jobs = [(ligand, Path(folder) / f"{index}.pdbqt") for index, ligand in enumerate(ligands)]
        shards = _worker_shards(jobs, workers, batch)
        start = perf_counter()
        try:
            status = _dispatch(trial_args, center, size, shards, search, num_modes, gnina, None)
        except (OSError, ValueError, RuntimeError, cl.Error) as exc:
            _log(f"workers {workers}, batch {batch}: {exc}", error=True)
            return None
        elapsed = perf_counter() - start
        if status == 130:
            raise KeyboardInterrupt
        if status or not all(path.is_file() for _, path in jobs):
            _log(f"workers {workers}, batch {batch}: incomplete trial", error=True)
            return None
    return elapsed


def _report(args, search, gpu, sample_size, winner, measurements):
    """Write search settings and trial timings for reuse on equivalent batch workers."""
    report = {
        "shoal_version": __version__,
        "backend": args.backend,
        "gpu": gpu.name,
        "driver": gpu.driver_version,
        "sample_size": sample_size,
        "search": {
            "starts": search.starts, "steps": search.steps, "rounds": search.rounds,
            "finalists": search.finalists, "refine_steps": search.refine_steps,
            "staged": search.staged, "scoring": args.scoring, "num_modes": args.num_modes,
            "warp_reduce": args.warp_reduce,
        },
        "recommendation": {
            "workers": winner[0], "batch": winner[1],
            "ligands_per_second": sample_size / median(measurements[winner]),
        },
        "trials": [
            {"workers": workers, "batch": batch, "wall_seconds": times}
            for (workers, batch), times in measurements.items()
        ],
    }
    with open_output(args.report, overwrite=False) as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def tune(args, center, size, search, num_modes, gnina):
    """Test a grid of scheduling settings and confirm the two fastest candidates."""
    if args.sample_size < 2 or any(value < 1 for value in (*args.worker_counts, *args.batch_sizes)):
        raise ValueError("Use at least two sampled ligands and positive worker counts and batch sizes")
    if args.report and (args.report.exists() or args.report.is_symlink()):
        raise ValueError(f"Tuning report already exists: {args.report}")
    if args.report and not args.report.parent.is_dir():
        raise ValueError(f"Tuning report directory does not exist: {args.report.parent}")

    ligands = _ligand_paths(args)
    count = min(args.sample_size, len(ligands))
    candidates = [
        (workers, batch)
        for workers, batch in product(sorted(set(args.worker_counts)), sorted(set(args.batch_sizes)))
        if workers * batch <= count
    ]
    if count < 2 or not candidates:
        raise ValueError("Supply a sample large enough for the candidates, or use smaller worker counts and batches")
    rng = Random(args.seed)
    sample = [ligands[index] for index in sorted(rng.sample(range(len(ligands)), count))]
    if len({ligand.resolve() for ligand in sample}) != count:
        raise ValueError("Use distinct ligand files in the tuning sample")
    for ligand in sample:
        if not ligand.is_file():
            raise ValueError(f"Input file does not exist or is not a file: {ligand}")

    gpu = _device(args.device, args.backend)
    _log(f"Tuning {gpu.name} ({args.backend}) with {count} ligands, "
         f"{search.starts} starts, {search.steps} steps")
    warmup = sample[:8]
    if _trial(args, center, size, warmup, search, num_modes, gnina, 1, len(warmup)) is None:
        raise ValueError("Calibration warm-up failed. Check the input files and GPU output above")

    rng.shuffle(candidates)
    measurements = {}
    for workers, batch in candidates:
        elapsed = _trial(args, center, size, sample, search, num_modes, gnina, workers, batch)
        measurements[workers, batch] = [elapsed]
        if elapsed is not None:
            _log(f"workers {workers}, batch {batch}: {count / elapsed:.2f} ligands/s")

    successful = sorted((key for key in measurements if measurements[key][0] is not None),
                        key=lambda key: (measurements[key][0], key))
    if not successful:
        raise ValueError("All tuning trials failed. Check the GPU output and try smaller batches or fewer workers")

    finalists = successful[:2]
    for order in (finalists[::-1], finalists):
        for workers, batch in order:
            times = measurements[workers, batch]
            if None not in times:
                times.append(_trial(args, center, size, sample, search, num_modes, gnina, workers, batch))
    confirmed = [key for key in finalists if None not in measurements[key]]
    if not confirmed:
        raise ValueError("The fastest configurations failed on repeat. Try smaller batches or fewer workers")

    winner = min(confirmed, key=lambda key: (median(measurements[key]), key))
    rate = count / median(measurements[winner])
    _log(f"Recommended: --workers {winner[0]} --batch {winner[1]} ({rate:.2f} ligands/s, median of 3 trials)")
    if args.report:
        _report(args, search, gpu, count, winner, measurements)
    return 0
