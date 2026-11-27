"""Validate docking jobs, distribute them across GPU workers, and write poses."""

import argparse
import multiprocessing as mp
from pathlib import Path
import queue
import sys
import threading

import pyopencl as cl

from .autogrid import AutoGrid
from .engine import SCORING_FUNCTIONS, DockingSession, Search, devices
from .gnina import GninaRescorer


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


def _drain(pending, failures):
    """Write finished results off the docking thread, preserving their order."""
    while True:
        item = pending.get()
        if item is None:
            return
        source, path, result = item
        # This thread must never die: the producer blocks on a full queue, so an
        # escaping exception here would hang the run instead of reporting it.
        try:
            result.write(path)
            timing = result.seconds
            per_ligand = timing["total"] / timing.get("jobs", 1)
            best = result.poses[0]
            cnn = f"  CNNscore {best.cnn_score:.4f}" if best.cnn_score is not None else ""
            print(f"{source.name}  {best.affinity:.2f} kcal/mol{cnn}  "
                  f"{per_ligand * 1000:.1f} ms  "
                  f"(maps {timing['maps'] * 1000:.1f} ms)  {path}", flush=True)
        except Exception as exc:  # noqa: BLE001 - reported, never propagated
            failures.append(path)
            print(f"{path}: {exc}", file=sys.stderr)


def _parser():
    """Define CLI options and source the search defaults from Search."""
    parser = argparse.ArgumentParser(description="Dock prepared PDBQT ligands on an OpenCL GPU.")
    inputs = parser.add_argument_group("Docking inputs and outputs")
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
    outputs = inputs.add_mutually_exclusive_group()
    outputs.add_argument("--out", type=Path, help="output PDBQT for one ligand")
    outputs.add_argument("--out-dir", type=Path, help="directory for <ligand>_out.pdbqt files")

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
    staging.add_argument("--auto-stage", action="store_true",
                         help="choose staged refinement from the budget and effective first batch per worker")

    gpu = parser.add_argument_group("GPU scheduling")
    gpu.add_argument("--list-devices", action="store_true", help="list OpenCL GPUs and exit")
    gpu.add_argument("--device", help="GPU index or unique name substring (default: prefer a discrete GPU)")
    gpu.add_argument("--batch", type=int, default=16, help="ligands per worker's GPU batch (default: %(default)s)")
    gpu.add_argument("--workers", type=int, default=7,
                     help="maximum concurrent processes on the selected GPU (default: %(default)s)")
    gpu.add_argument("--warp-reduce", action="store_true", help="enable NVIDIA warp shuffles for energy reduction")
    gpu.add_argument("--no-shapes", action="store_true", help="always use the full-size kernel")
    gpu.add_argument("--no-sort-batches", action="store_true", help="batch ligands in input order")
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


def _worker(args, center, size, jobs, search, candidate_modes, gnina):
    """Run a shard in a subprocess and report its status to the launcher."""
    try:
        raise SystemExit(_dock_shard(args, center, size, jobs, search, candidate_modes, gnina))
    except (OSError, ValueError, RuntimeError, cl.Error) as exc:
        print(f"shoal: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
    except KeyboardInterrupt:
        raise SystemExit(130) from None


def _run_workers(args, center, size, shards, search, candidate_modes, gnina):
    """Start independent workers with fresh OpenCL contexts."""
    context = mp.get_context("spawn")
    children = []
    try:
        for index, jobs in enumerate(shards, start=1):
            child = context.Process(target=_worker, name=f"shoal-worker-{index}",
                                    args=(args, center, size, jobs, search, candidate_modes, gnina))
            child.start()
            children.append(child)
        failed = False
        for child in children:
            child.join()
            if child.exitcode != 0:
                failed = True
                print(f"{child.name} exited with status {child.exitcode}", file=sys.stderr)
        return int(failed)
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
        for child in children:
            child.join()
            child.close()


def _dock_shard(args, center, size, jobs, search, candidate_modes, gnina):
    """Reuse one session across a shard and overlap pose output with docking."""
    session = DockingSession(
        args.receptor, center, size, args.spacing, args.device,
        shapes=not args.no_shapes, sort_batches=not args.no_sort_batches,
        warp_reduce=args.warp_reduce, scoring=args.scoring,
        vina_weights=args.vina_weights, maps=args.maps, flex=args.flex,
    )
    setup = sum(session.setup_seconds.values())
    print(f"{session.device.name}  |  setup {setup * 1000:.1f} ms", flush=True)
    failures = 0
    # Parse on the docking thread to avoid GIL contention with a Python reader.
    prepared = []
    for ligand, path in jobs:
        try:
            prepared.append((session.prepare_ligand(ligand), ligand, path))
        except (OSError, ValueError) as exc:
            failures += 1
            print(f"{ligand}: {exc}", file=sys.stderr)

    if args.auto_stage:
        search = session.resolve_search(search, [item[0] for item in prepared], args.batch)
        mode = "staged" if search.staged else "fixed"
        print(f"Automatic staging selected {mode} refinement", flush=True)

    # Writing a batch's PDBQT is disk-bound and releases the GIL, so a single
    # consumer thread overlaps it with the next batch's GPU work. One consumer
    # on a FIFO keeps the output order identical to writing inline.
    write_failures = []
    pending = queue.Queue(maxsize=4 * args.batch)
    writer = threading.Thread(target=_drain, args=(pending, write_failures), daemon=True)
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
                print(f"{', '.join(source.name for _, source, _ in group)}: {exc}",
                      file=sys.stderr)
                continue
            for (_, source, path), result in zip(group, results, strict=True):
                pending.put((source, path, result))
    finally:
        # Results already docked must reach disk even if a later batch fails,
        # so the sentinel and the join happen on every exit path.
        pending.put(None)
        writer.join()
    return int(failures + len(write_failures) > 0)


def main(argv=None):
    """Run the CLI and return a process exit status."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.list_devices:
            for index, gpu in enumerate(devices()):
                print(f"{index}  {gpu.name}  ({gpu.platform.name})")
            return 0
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
        ligands = list(args.ligand or [])
        if args.ligand_dir is not None:
            ligands.extend(sorted(args.ligand_dir.glob("*.pdbqt")))
        if args.ligand_index is not None:
            ligands.extend(read_index(args.ligand_index))
        if not ligands:
            parser.error("supply at least one prepared ligand with --ligand, --ligand-dir, "
                         "or --ligand-index")
        if args.batch < 1:
            parser.error("--batch must be positive")
        if args.workers < 1:
            parser.error("--workers must be positive")
        if args.out is not None and len(ligands) != 1:
            parser.error("multiple ligands require --out-dir or individual default paths")
        output = [args.out or (args.out_dir or path.parent) / f"{path.stem}_out.pdbqt"
                  for path in ligands]
        resolved_inputs = {path.resolve() for path in ligands}
        if args.receptor is not None:
            resolved_inputs.add(args.receptor.resolve())
        if args.flex is not None:
            resolved_inputs.add(args.flex.resolve())
        if gnina is not None:
            resolved_inputs.update((gnina.receptor, Path(gnina.executable)))
        if args.maps is not None:
            maps = AutoGrid(args.maps)
            resolved_inputs.update(path.resolve() for path in (*maps.paths, args.maps))
        resolved_outputs = {path.resolve() for path in output}
        if len(resolved_outputs) != len(output) or resolved_inputs & resolved_outputs:
            parser.error("each output path must be unique and distinct from the inputs")
        search = Search(args.starts, args.steps, args.rounds, args.finalists,
                        args.refine_steps, staged="auto" if args.auto_stage else args.staged)
        candidate_modes = max(args.num_modes, min(9, search.finalists)) if gnina else args.num_modes
        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
        jobs = list(zip(ligands, output, strict=True))
        shards = _worker_shards(jobs, args.workers, args.batch)
        print(f"Docking {len(jobs)} ligand(s) with {len(shards)} worker(s), "
              f"batch {args.batch}, {search.starts} starts, {search.steps} steps, "
              f"{args.scoring} scoring", flush=True)
        if len(shards) == 1:
            return _dock_shard(args, center, size, shards[0], search, candidate_modes, gnina)
        return _run_workers(args, center, size, shards, search, candidate_modes, gnina)
    except (OSError, ValueError, RuntimeError, cl.Error) as exc:
        print(f"shoal: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
