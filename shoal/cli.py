"""Validate docking jobs, distribute them across GPU workers, and write poses."""

import argparse
import csv
from contextlib import ExitStack, contextmanager, nullcontext
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
from tempfile import TemporaryDirectory
import threading

import pyopencl as cl

from . import __version__
from .autogrid import AutoGrid
from .engine import SCORING_FUNCTIONS, DockingSession, Search, _device, devices
from .gnina import GninaRescorer
from .output import open_output


_SCORE_COLUMNS = ("ligand", "best_score", "pose_path", "status", "error", "cnn_score")


def read_box(path):
    """Read a Vina-style file and return its box center and size in angstroms."""
    values = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.split("#", 1)[0].partition("=")
        key = key.strip()
        if sep and key in {f"{group}_{axis}" for group in ("center", "size") for axis in "xyz"}:
            values[key] = float(value)
    try:
        return tuple(tuple(values[f"{group}_{axis}"] for axis in "xyz")
                     for group in ("center", "size"))
    except KeyError as exc:
        raise ValueError(f"{path}: missing {exc.args[0]}") from exc


def read_index(path):
    """Read a list of ligand paths, one per line, ignoring blanks and comments."""
    path = Path(path)
    entries = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        candidate = Path(entry)
        entries.append(candidate if candidate.is_absolute() else path.parent / candidate)
    if not entries:
        raise ValueError(f"{path}: no ligand paths listed")
    return entries


def _log(message, *, error=False):
    """Write a diagnostic without making redirected console failures fatal."""
    stream = sys.stderr if error else sys.stdout
    if stream is None:
        return
    try:
        if stream.encoding:
            message = message.encode(stream.encoding, "backslashreplace").decode(stream.encoding)
        print(message, file=stream, flush=True)
    except (OSError, ValueError):
        pass


def _drain(pending, failures, *, overwrite=True, outcomes=None, quiet=False):
    """Write finished results off the docking thread, preserving their order."""
    while True:
        item = pending.get()
        if item is None:
            return
        source, path, result = item
        # This thread must never die: the producer blocks on a full queue, so an
        # escaping exception here would hang the run instead of reporting it.
        try:
            best = result.poses[0]
            result.write(path, overwrite=overwrite)
        except Exception as exc:  # noqa: BLE001 - reported, never propagated
            failures.append(path)
            if outcomes is not None:
                outcomes[path] = ("", "write_error", str(exc), "")
            _log(f"{path}: {exc}", error=True)
            continue
        if outcomes is not None:
            outcomes[path] = (best.affinity, "ok", "", best.cnn_score)
        if quiet:
            continue
        timing = result.seconds
        per_ligand = timing["total"] / timing.get("jobs", 1)
        cnn = f"  CNNscore {best.cnn_score:.4f}" if best.cnn_score is not None else ""
        _log(f"{source.name}  {best.affinity:.2f} kcal/mol{cnn}  "
             f"{per_ligand * 1000:.1f} ms  (maps {timing['maps'] * 1000:.1f} ms)  {path}")


def _parser(*, tuning=False):
    """Define CLI options and source the search defaults from Search."""
    description = ("Measure GPU batch throughput on a sample of prepared PDBQT ligands."
                   if tuning else "Dock prepared PDBQT ligands on an OpenCL GPU.")
    parser = argparse.ArgumentParser(
        prog="shoal autotune" if tuning else None, description=description,
        epilog=None if tuning else "For optional batch tuning, run shoal autotune --help.",
    )
    parser.add_argument("--version", action="version", version=f"Shoal {__version__}")
    inputs = parser.add_argument_group("Docking inputs" if tuning else "Docking inputs and outputs")
    receptor = inputs.add_mutually_exclusive_group()
    receptor.add_argument("--receptor", type=Path, help="rigid receptor PDBQT for receptor-based scoring")
    receptor.add_argument("--maps", type=Path, help="AutoGrid map prefix for AutoDock4")
    inputs.add_argument("--flex", type=Path, help="flexible side-chain PDBQT paired with --receptor or --maps")
    inputs.add_argument("--ligand", type=Path, nargs="+", help="one or more prepared PDBQT paths")
    inputs.add_argument("--ligand-dir", type=Path, help="directory of prepared *.pdbqt ligands")
    inputs.add_argument("--ligand-index", type=Path,
                        help="one ligand PDBQT path per line, relative to the index directory or absolute")
    inputs.add_argument("--config", type=Path, help="Vina-style box file with center_* and size_*")
    inputs.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"), help="box center in Å")
    inputs.add_argument("--size", nargs=3, type=float, metavar=("X", "Y", "Z"), help="box dimensions in Å")
    inputs.add_argument("--spacing", type=float, help="receptor-based map spacing in Å (default: 0.375)")
    if not tuning:
        outputs = inputs.add_mutually_exclusive_group()
        outputs.add_argument("--out", type=Path, help="output PDBQT for one ligand")
        outputs.add_argument("--out-dir", type=Path,
                             help="directory for <ligand>_out.pdbqt files (library default: ./docked)")
        inputs.add_argument("--summary", type=Path, help="score CSV path (library default: <out-dir>/scores.csv)")
        inputs.add_argument("--overwrite", action="store_true", help="replace existing pose and score files")

    scoring = parser.add_argument_group("Scoring")
    scoring.add_argument("--scoring", choices=SCORING_FUNCTIONS, default="vina",
                         help="function used in search and refinement (default: %(default)s)")
    scoring.add_argument("--vina-weights", nargs=5, type=float,
                         metavar=("GAUSS1", "GAUSS2", "REPULSION", "HYDROPHOBIC", "HBOND"),
                         help="override the five Vina contact weights")
    scoring.add_argument("--gnina-rescore", nargs="?", const="gnina", metavar="EXECUTABLE",
                         help="rerank retained poses with an external GNINA executable")
    scoring.add_argument("--gnina-model", metavar="MODEL", help="GNINA CNN model or ensemble (default: default)")
    scoring.add_argument("--gnina-receptor", type=Path, help="receptor structure for GNINA when using --maps")

    search = parser.add_argument_group("Search and refinement")
    defaults = Search()
    search.add_argument("--starts", type=int, default=defaults.starts,
                        help="initial poses per ligand (default: %(default)s)")
    search.add_argument("--steps", type=int, default=defaults.steps,
                        help="relaxation steps per search round (default: %(default)s)")
    search.add_argument("--rounds", type=int, default=defaults.rounds,
                        help="reseed rounds after the initial search (default: %(default)s)")
    search.add_argument("--finalists", type=int, default=defaults.finalists,
                        help="maximum retained candidates per ligand (default: %(default)s)")
    search.add_argument("--refine-steps", type=int, default=defaults.refine_steps,
                        help="steps in final refinement (default: %(default)s)")
    search.add_argument("--seed", type=int, default=42, help="pose search seed (default: %(default)s)")
    search.add_argument("--num-modes", type=int, default=9,
                        help="maximum poses written per ligand (default: %(default)s)")
    staging = search.add_mutually_exclusive_group()
    staging.add_argument("--staged", action="store_true",
                         help="relax every candidate briefly, then continue selected poses (default: fixed refinement)")
    if not tuning:
        staging.add_argument("--auto-stage", action="store_true",
                             help="choose staged refinement from the budget and effective first batch per worker")

    gpu = parser.add_argument_group("GPU scheduling")
    gpu.add_argument("--device", help="GPU index or unique name substring (default: prefer a discrete GPU)")
    if not tuning:
        gpu.add_argument("--backend", choices=("opencl", "cuda"), default="opencl",
                         help="GPU compute backend (CUDA is experimental)")
        gpu.add_argument("--list-devices", action="store_true", help="list GPUs for the selected backend and exit")
        gpu.add_argument("--batch", type=int, default=16, help="ligands per worker's GPU batch (default: %(default)s)")
        gpu.add_argument("--workers", type=int, default=7,
                         help="maximum concurrent processes on the selected GPU (default: %(default)s)")
    gpu.add_argument("--share-receptor-maps", action=argparse.BooleanOptionalAction, default=None,
                     help="share one GPU map allocation across workers (automatic on supported NVIDIA Windows/Linux)")
    gpu.add_argument("--warp-reduce", action="store_true", help="enable NVIDIA warp shuffles for energy reduction")
    gpu.add_argument("--no-shapes", action="store_true", help="always use the full-size kernel")
    gpu.add_argument("--no-sort-batches", action="store_true", help="batch ligands in input order")
    if tuning:
        parser.set_defaults(backend="opencl")
        from .autotune import add_options

        add_options(parser)
    return parser


def _worker_shards(jobs, workers, batch):
    """Distribute whole batches across workers, with at most one short tail."""
    full_batches = len(jobs) // batch
    workers = min(workers, max(1, full_batches))
    batches_per_worker, extra_batches = divmod(full_batches, workers)
    first = 0
    shards = []
    for worker in range(workers):
        count = batches_per_worker + (worker < extra_batches)
        end = first + count * batch
        if worker == workers - 1:
            end = len(jobs)
        shards.append(jobs[first:end])
        first = end
    return shards


def _run_shard(args, center, size, jobs, search, candidate_modes, gnina, report_path, shared_maps=None):
    """Dock one shard and convert setup errors to a nonzero exit status."""
    try:
        return _dock_shard(args, center, size, jobs, search, candidate_modes, gnina, report_path, shared_maps)
    except (OSError, ValueError, RuntimeError, cl.Error) as exc:
        _log(f"shoal: {exc}", error=True)
        return 1
    except KeyboardInterrupt:
        return 130


def _worker(args, center, size, jobs, search, candidate_modes, gnina, report_path, shared_maps=None):
    """Run one shard in a subprocess and return its status to the launcher."""
    raise SystemExit(_run_shard(args, center, size, jobs, search, candidate_modes, gnina, report_path, shared_maps))


def _run_workers(args, center, size, shards, search, candidate_modes, gnina, report_paths, shared_maps=None):
    """Start independent workers with fresh OpenCL contexts."""
    context = mp.get_context("spawn")
    children = []
    try:
        for index, (jobs, report) in enumerate(zip(shards, report_paths, strict=True), start=1):
            child = context.Process(target=_worker, name=f"shoal-worker-{index}",
                                    args=(args, center, size, jobs, search, candidate_modes, gnina, report, shared_maps))
            child.start()
            children.append(child)
        failed = False
        for child in children:
            child.join()
            if child.exitcode != 0:
                failed = True
                _log(f"{child.name} exited with status {child.exitcode}", error=True)
        return int(failed)
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
        for child in children:
            child.join()
            child.close()


def _open_session(args, center, size, *, map_storage=None):
    """Create a worker or map builder with the same scoring and grid settings."""
    return DockingSession(args.receptor, center, size, args.spacing, args.device,
                          shapes=not args.no_shapes,
                          sort_batches=not args.no_sort_batches, warp_reduce=args.warp_reduce,
                          scoring=args.scoring, vina_weights=args.vina_weights, maps=args.maps,
                          flex=args.flex, backend=args.backend, _map_storage=map_storage)


@contextmanager
def _prepare_shared_maps(args, center, size):
    """Build the maps once and keep the exported allocation live for all workers."""
    from ._shared_maps import SharedMaps, allocate_handle, imported_buffer, worker_handle

    with ExitStack() as owner, ExitStack() as builder:
        allocation = None

        def create(session, size):
            """Use the exportable allocation as the destination of map construction."""
            nonlocal allocation
            handle, capacity = owner.enter_context(allocate_handle(session.device, size))
            allocation = handle, size, capacity
            return builder.enter_context(imported_buffer(
                session.context, session.queue, handle, capacity, read_only=False))

        session = _open_session(args, center, size, map_storage=create)
        session.prepare_maps()
        handle, size, capacity = allocation
        shared_maps = SharedMaps(os.getpid(), worker_handle(handle), size, capacity, frozenset(session._mapped))
        # Finish writes and release ownership before any child acquires the maps.
        builder.close()
        del session
        _log(f"Shared receptor maps: one {size / 2**20:.2f} MiB allocation "
             f"({capacity / 2**20:.2f} MiB reserved)")
        yield shared_maps


@contextmanager
def _worker_maps(args, center, size, shared_maps):
    """Attach the immutable parent buffer, with a private fallback in automatic mode."""
    if shared_maps is None:
        yield _open_session(args, center, size)
        return

    from ._shared_maps import SharedMapsUnavailable, duplicate_handle, imported_buffer

    with ExitStack() as maps:
        try:
            handle = maps.enter_context(duplicate_handle(shared_maps.owner_pid, shared_maps.handle))

            def attach(session, size):
                """Import the parent's allocation into this worker's context."""
                if size != shared_maps.size:
                    raise SharedMapsUnavailable("Worker receptor map size differs from the shared maps")
                return maps.enter_context(imported_buffer(
                    session.context, session.queue, handle, shared_maps.capacity, read_only=True))

            session = _open_session(args, center, size, map_storage=attach)
        except (OSError, AttributeError, SharedMapsUnavailable, cl.Error) as exc:
            if args.share_receptor_maps is True:
                raise
            maps.close()
            _log(f"Shared receptor maps unavailable to worker; using private maps ({exc})", error=True)
            session = _open_session(args, center, size)
        else:
            session._mapped.update(shared_maps.atom_types)
        yield session


def _dock_shard(args, center, size, jobs, search, candidate_modes, gnina, report_path, shared_maps=None):
    """Dock one shard while keeping its private or borrowed map allocation live."""
    with _worker_maps(args, center, size, shared_maps) as session:
        return _dock_jobs(session, args, jobs, search, candidate_modes, gnina, report_path)


def _dock_jobs(session, args, jobs, search, candidate_modes, gnina, report_path):
    """Reuse one session across a shard and overlap pose output with docking."""
    quiet = getattr(args, "quiet", False)
    if not quiet:
        setup = sum(session.setup_seconds.values())
        _log(f"{session.device.name}  |  setup {setup * 1000:.1f} ms")
    failures = 0
    outcomes = {} if report_path is not None else None
    # Parse on the docking thread to avoid GIL contention with a Python reader.
    prepared = []
    for ligand, path in jobs:
        try:
            prepared.append((session.prepare_ligand(ligand), ligand, path))
        except (OSError, ValueError) as exc:
            failures += 1
            if outcomes is not None:
                outcomes[path] = ("", "input_error", str(exc), "")
            _log(f"{ligand}: {exc}", error=True)

    if args.auto_stage:
        search = session.resolve_search(search, [item[0] for item in prepared], args.batch)
        mode = "staged" if search.staged else "fixed"
        _log(f"Automatic staging selected {mode} refinement")

    # Writing a batch's PDBQT is disk-bound and releases the GIL, so a single
    # consumer thread overlaps it with the next batch's GPU work. One consumer
    # on a FIFO keeps the output order identical to writing inline.
    write_failures = []
    pending = queue.Queue(maxsize=4 * args.batch)
    writer = threading.Thread(target=_drain, args=(pending, write_failures),
                              kwargs={"overwrite": args.overwrite, "outcomes": outcomes, "quiet": quiet}, daemon=True)
    writer.start()

    # One batched launch covers several ligands against the shared maps.
    step = 1 if len(prepared) == 1 else args.batch
    try:
        for first in range(0, len(prepared), step):
            group = prepared[first:first + step]
            try:
                if len(group) == 1:
                    results = [session.dock(group[0][0], seed=args.seed,
                                            num_modes=candidate_modes, search=search)]
                else:
                    results = session.dock_many([item for item, _, _ in group],
                                                seed=args.seed, num_modes=candidate_modes,
                                                search=search, max_jobs=args.batch)
                if gnina is not None:
                    results = gnina.rescore(results, num_modes=args.num_modes)
            except (OSError, ValueError, RuntimeError, cl.Error) as exc:
                failures += len(group)
                if outcomes is not None:
                    for _, _, path in group:
                        outcomes[path] = ("", "dock_error", str(exc), "")
                _log(f"{', '.join(source.name for _, source, _ in group)}: {exc}", error=True)
                continue
            for (_, source, path), result in zip(group, results, strict=True):
                pending.put((source, path, result))
    finally:
        # Results already docked must reach disk even if a later batch fails,
        # so the sentinel and the join happen on every exit path.
        pending.put(None)
        writer.join()
        if report_path is not None:
            with report_path.open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerows((path, *result) for path, result in outcomes.items())
    return int(failures + len(write_failures) > 0)


def _ligand_paths(args):
    """Collect ligand paths in the order used for docking or tuning."""
    ligands = list(args.ligand or [])
    if args.ligand_dir is not None:
        if not args.ligand_dir.is_dir():
            raise ValueError(f"Ligand directory does not exist or is not a directory: {args.ligand_dir}")
        discovered = sorted(path for path in args.ligand_dir.glob("*.pdbqt") if path.is_file())
        if not discovered:
            raise ValueError(f"No PDBQT ligands in {args.ligand_dir}")
        ligands.extend(discovered)
    if args.ligand_index is not None:
        ligands.extend(read_index(args.ligand_index))
    if not ligands:
        raise ValueError("Supply at least one ligand with --ligand, --ligand-dir, or --ligand-index")
    return ligands


def _plan_outputs(args, gnina):
    """Validate supplied files and choose distinct pose and report destinations."""
    ligands = _ligand_paths(args)
    if args.out is not None and len(ligands) != 1:
        raise ValueError("Use --out-dir for multiple ligands")

    inputs = [*ligands, *(path for path in (args.receptor, args.flex, args.config, args.ligand_index)
                          if path is not None)]
    if gnina is not None:
        inputs.extend((gnina.receptor, Path(gnina.executable)))
    for path in inputs:
        if not path.is_file():
            raise ValueError(f"Input file does not exist or is not a file: {path}")
    if args.maps is not None:
        inputs.extend((*AutoGrid(args.maps).paths, args.maps))

    library = len(ligands) > 1 or args.ligand_dir is not None or args.ligand_index is not None
    out_dir = args.out_dir
    if library and args.out is None and out_dir is None:
        out_dir = Path("docked")
    poses = [args.out or (out_dir or source.parent) / f"{source.stem}_out.pdbqt"
             for source in ligands]
    if args.ligand_dir is not None:
        scanned = args.ligand_dir.resolve()
        if any(path.parent.resolve() == scanned for path in poses):
            raise ValueError("Choose a pose output directory separate from --ligand-dir")

    summary = args.summary
    if summary is None and library:
        summary = poses[0].parent / "scores.csv"
    destinations = poses if summary is None else [*poses, summary]
    resolved = {path.resolve() for path in destinations}
    if len(resolved) != len(destinations) or resolved & {path.resolve() for path in inputs}:
        raise ValueError("Each output path must be unique and distinct from the inputs")
    for path in destinations:
        if path.is_dir():
            raise ValueError(f"Output path is a directory: {path}")
        if not args.overwrite and (path.exists() or path.is_symlink()):
            raise ValueError(f"Output already exists: {path}. Choose a new destination or use --overwrite")
    for folder in {path.parent for path in destinations}:
        folder.mkdir(parents=True, exist_ok=True)
    return list(zip(ligands, poses, strict=True)), summary


def _write_summary(path, shards, report_paths, *, overwrite):
    """Merge worker reports in input order, filling in jobs that never reported."""
    successes = 0
    total = 0
    with open_output(path, overwrite=overwrite, newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(_SCORE_COLUMNS)
        for jobs, report in zip(shards, report_paths, strict=True):
            records = {}
            if report.is_file():
                with report.open(encoding="utf-8", newline="") as data:
                    records = {pose: (score, status, error, cnn)
                               for pose, score, status, error, cnn in csv.reader(data)}
            for ligand, pose in jobs:
                score, status, error, cnn = records.get(
                    str(pose), ("", "worker_error", "Worker produced no result. See the console log.", "")
                )
                writer.writerow((ligand, score, pose, status, error, cnn))
                total += 1
                successes += status == "ok"
    _log(f"Saved results for {successes} of {total} ligands. Score summary: {path}")
    return successes == total


@contextmanager
def _worker_shared_maps(args, center, size):
    """Choose one shared allocation on supported NVIDIA Windows or Linux systems."""
    if args.backend == "cuda":
        yield None
        return
    if args.share_receptor_maps is False or (args.share_receptor_maps is None and sys.platform not in ("win32", "linux")):
        yield None
        return

    from ._shared_maps import SharedMapsUnavailable, supports_sharing

    if not supports_sharing(_device(args.device)):
        if args.share_receptor_maps is True:
            raise SharedMapsUnavailable("Shared receptor maps require a supported NVIDIA Windows or Linux driver")
        yield None
        return

    with ExitStack() as owner:
        try:
            maps = owner.enter_context(_prepare_shared_maps(args, center, size))
        except (OSError, AttributeError, SharedMapsUnavailable, cl.Error) as exc:
            if args.share_receptor_maps is True:
                raise
            _log(f"Shared receptor maps unavailable; using private maps ({exc})", error=True)
            maps = None
        yield maps


def _dispatch(args, center, size, shards, search, candidate_modes, gnina, summary):
    """Run the workers and publish one library CSV without sharing open files."""
    temporary = TemporaryDirectory(prefix="shoal-scores-") if summary is not None else nullcontext(None)
    with temporary as folder:
        reports = [Path(folder) / f"{index}.csv" if folder else None for index in range(len(shards))]
        if len(shards) == 1:
            status = _run_shard(args, center, size, shards[0], search, candidate_modes, gnina, reports[0])
        else:
            with _worker_shared_maps(args, center, size) as shared_maps:
                status = _run_workers(args, center, size, shards, search, candidate_modes, gnina,
                                      reports, shared_maps)
        if summary is not None and not _write_summary(summary, shards, reports, overwrite=args.overwrite):
            return status or 1
        return status


def main(argv=None):
    """Run the CLI and return a process exit status."""
    argv = list(sys.argv[1:] if argv is None else argv)
    tuning = argv[:1] == ["autotune"]
    parser = _parser(tuning=tuning)
    args = parser.parse_args(argv[1:] if tuning else argv)
    try:
        if not tuning and args.list_devices:
            available = devices() if args.backend == "opencl" else devices(args.backend)
            if not available:
                if args.backend == "cuda":
                    raise ValueError("No CUDA GPU found. Check your NVIDIA GPU driver")
                raise ValueError("No OpenCL GPU found. Install your GPU's OpenCL runtime and try again")
            for index, gpu in enumerate(available):
                _log(f"{index}  {gpu.name}  ({gpu.platform.name})")
            return 0
        if args.backend == "cuda" and args.share_receptor_maps is True:
            raise ValueError("--share-receptor-maps requires --backend opencl")
        if args.scoring == "ad4":
            if args.maps is None:
                parser.error("AutoDock4 requires --maps")
            if any(value is not None for value in (args.config, args.center, args.size, args.spacing)):
                parser.error("AutoDock4 takes the box and spacing from --maps")
            center = size = None
        elif args.receptor is None:
            parser.error(f"{args.scoring} requires --receptor")
        elif args.config is not None:
            if args.center is not None or args.size is not None:
                parser.error("use --config or both --center and --size")
            center, size = read_box(args.config)
        else:
            if args.center is None or args.size is None:
                parser.error("supply --config or both --center and --size")
            center, size = args.center, args.size
        gnina = None
        if args.gnina_rescore is not None:
            gnina_receptor = args.gnina_receptor or args.receptor
            if gnina_receptor is None:
                parser.error("supply --gnina-receptor when rescoring a --maps run")
            gnina = GninaRescorer(args.gnina_rescore, gnina_receptor, args.gnina_model or "default")
        elif args.gnina_model is not None or args.gnina_receptor is not None:
            parser.error("--gnina-model and --gnina-receptor require --gnina-rescore")
        if not tuning:
            if args.batch < 1:
                parser.error("--batch must be positive")
            if args.workers < 1:
                parser.error("--workers must be positive")
        search = Search(args.starts, args.steps, args.rounds, args.finalists,
                        args.refine_steps, staged="auto" if not tuning and args.auto_stage else args.staged)
        if not 1 <= args.num_modes <= search.finalists:
            parser.error("--num-modes must be between 1 and --finalists")
        candidate_modes = max(args.num_modes, min(9, search.finalists)) if gnina else args.num_modes
        if tuning:
            from .autotune import tune

            return tune(args, center, size, search, candidate_modes, gnina)
        jobs, summary = _plan_outputs(args, gnina)
        shards = _worker_shards(jobs, args.workers, args.batch)
        _log(f"Docking {len(jobs)} ligand(s) with {len(shards)} worker(s), "
             f"batch {args.batch}, {search.starts} starts, {search.steps} steps, {args.scoring} scoring")
        return _dispatch(args, center, size, shards, search, candidate_modes, gnina, summary)
    except (OSError, ValueError, RuntimeError, cl.Error) as exc:
        _log(f"shoal: {exc}", error=True)
        return 1
    except KeyboardInterrupt:
        return 130
