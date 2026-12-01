"""GPU receptor maps, independent pose searches, and exact-contact refinement."""

from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
import sys
import time
from typing import Literal

import numpy as np
import pyopencl as cl

from .autogrid import AutoGrid, MAP_TYPES
from .flexible import (
    MAX_FLEX_ATOMS, MAX_FLEX_TORSIONS, FlexibleJob, FlexibleReceptor, join_ligand, read_flexible_receptor,
)
from .output import open_output
from .structure import SMINA_CHARGE_MAP, Ligand, prepare_ad4, prepare_smina, read_ligand, read_receptor


_TILE = 5
_WIDTH = 32
_TILE_LANES = 128
_N_TYPES = 17
_POSES_PER_LAUNCH = 8192
_CLUSTER_WINDOW = 256
_RANK_BLOCK = 1024
_RANK_LANES = 256
# keep_poses holds BLOCKED_WORDS 32-bit words of decisions in local memory.
_SELECT_LIMIT = 256
_SELECT_WINDOWS = (128, 640)
# Python API batch cap. The CLI sets its own cap for concurrent screening.
_BATCH_JOBS = 32
# The relaxation kernel declares its scratch memory for the largest ligand it
# can take, and that reservation decides how many poses fit on a compute unit
# at once. Building the same kernel at smaller bounds lets drug-sized ligands
# keep more poses in flight. The last entry is the scope limit.
_SHAPES = ((32, 8), (48, 12), (64, 16), (128, 32))
_FLEX_SHAPES = ((160, 64), (MAX_FLEX_ATOMS, MAX_FLEX_TORSIONS))
_VARIANTS = ("baseline", "optimized", "ranked")
_SMINA_AFFINITY = {
    "dkoes_scoring": (0.317267, -2.469020),
    "dkoes_fast": (0.285035, -2.467357),
}
SCORING_FUNCTIONS = ("vina", "vinardo", "ad4", *_SMINA_AFFINITY)
_VINA_WEIGHT_NAMES = ("GAUSS1", "GAUSS2", "REPULSION", "HYDROPHOBIC", "HBOND")
# Element identity per scoring type, for symmetry-corrected pose RMSD.
_ELEMENTS = np.asarray([0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9])


def _batch_source(source):
    """Derive a multi-ligand relaxation kernel from the single-ligand one.

    A workgroup takes its ligand descriptor from the second grid dimension,
    independently of its pose index, so one launch can cover several ligands.
    The arithmetic is the untouched body of ``relax``, which keeps batched
    poses bit-identical to sequential ones.

    The signature and first statement are matched against docking.cl.
    The packed descriptor indices here must agree with _relax_many().
    """
    marker = "__attribute__((reqd_work_group_size(WIDTH, 1, 1)))\nkernel void relax("
    _, declaration, kernel = source.partition(marker)
    if not declaration:
        raise ValueError("Could not find the relaxation kernel")
    parameters, body = kernel.split("\n) {\n", maxsplit=1)
    parameters, _ = parameters.split("int4 dims, int4 tiles, int atoms,", maxsplit=1)
    parameters += "int4 dims, int4 tiles, int iterations, float rate, int exact, int pose_offset,\n"
    parameters += "    global const int *jobs"
    old_preamble = "    int lane = get_local_id(0), pose = get_group_id(0) + pose_offset;\n"
    if not body.startswith(old_preamble):
        raise ValueError("Could not identify the relaxation kernel pose index")
    preamble = """    int lane = get_local_id(0), pose = get_group_id(0) + pose_offset;
#ifdef SHOAL_FLEX
    global const int *job = jobs + 12 * get_group_id(1);
    int ligand_atoms = job[10];
    membership += job[11];
#else
    global const int *job = jobs + 10 * get_group_id(1);
    membership += job[6];
#endif
    if (pose >= job[2]) return;
    int atoms = job[0], torsions = job[1];
    initial += job[3];
    states += job[3];
    scores += job[4];
    if (output_coords != 0) output_coords += job[5];
    base += job[6];
#ifdef SHOAL_CHARGES
    charges += job[6];
#endif
    axes += job[7];
    unit_axes += job[7];
    peer_offsets += job[8];
    peers += job[9];
"""
    declaration = marker.replace("relax(", "relax_batch(") + parameters
    return source + "\n" + declaration + "\n) {\n" + preamble + body.removeprefix(old_preamble)


def _job_bytes(ligand, search, alignment, scoring="vina"):
    """Estimate the peak live bytes for one job's share of the packed buffers."""
    atoms, torsions = len(ligand.coords), len(ligand.axes)
    coordinate_bytes = 16 * atoms
    state_bytes = 4 * (7 + torsions)
    peers = ligand.ad4.peers if scoring == "ad4" else ligand.peers
    atom_bytes = 28 if scoring in ("ad4", "dkoes_scoring") else 24
    metadata_bytes = 52 if isinstance(ligand, FlexibleJob) else 44
    packed_bytes = atom_bytes * atoms + 24 * torsions + 4 * sum(map(len, peers)) + metadata_bytes
    packed_bytes += 4 * atoms * max(0, (torsions - 1) // 32)
    alignment_bytes = (alignment - 1) * 16

    def phase(poses, previous):
        """Estimate live bytes while the previous pass's coordinates are still referenced."""
        return (poses * (2 * state_bytes + 8 + coordinate_bytes) +
                previous * coordinate_bytes + 2 * alignment_bytes)

    next_poses = search.starts
    peak = phase(next_poses, 0)
    if search.rounds:
        previous = next_poses
        half = search.starts // 2
        next_poses = half + max(half // 8, 1) + search.finalists
        peak = max(peak, phase(next_poses, max(next_poses, previous)))
    return packed_bytes + max(peak, phase(search.finalists, next_poses))


@dataclass(frozen=True)
class Search:
    """Pose-search budgets and the refinement policy for one docking run.

    Starts sets the initial population size. Steps sets the relaxation budget
    for the initial pass and each reseed round. Finalists caps the poses
    carried forward and refined, and refine_steps sets the final pass budget.
    """

    starts: int = 2048
    steps: int = 60
    rounds: int = 3
    finalists: int = 48
    refine_steps: int = 54
    staged: bool | Literal["auto"] = False

    def __post_init__(self):
        """Validate that the search fits the engine's supported parameter ranges."""
        if not (32 <= self.starts <= 65536 and 1 <= self.steps <= 512 and
                0 <= self.rounds <= 8 and 1 <= self.finalists <= self.starts and
                1 <= self.refine_steps <= 256):
            raise ValueError("Invalid search size, step count, or finalist count")
        if self.staged not in (False, True, "auto"):
            raise ValueError("staged must be False, True, or 'auto'")

    def for_batch(self, batch_size):
        """Resolve automatic staging once for a docking workload."""
        if self.staged != "auto":
            return self
        enabled = self.steps >= 120 and (
            self.starts >= 4096 or (self.starts >= 2048 and batch_size >= 8)
        )
        return replace(self, staged=enabled)


@dataclass(frozen=True)
class Pose:
    """One output mode with ligand coordinates, scores, and optional side chains."""

    coords: np.ndarray
    affinity: float
    intermolecular: float
    intramolecular: float
    rmsd_lower: float
    rmsd_upper: float
    cnn_score: float | None = None
    cnn_affinity: float | None = None
    flex_coords: np.ndarray | None = None


@dataclass
class Result:
    """Ranked modes from one ligand and the associated timings in seconds.

    For batched docking, the timings describe the whole batch and
    seconds["jobs"] gives the number of ligands contributing to them.
    """

    ligand: Ligand
    poses: list[Pose]
    seconds: dict[str, float]
    scoring: str | None = None
    flex: FlexibleReceptor | None = None

    def write(self, path, *, overwrite=True):
        """Write a PDBQT model per pose, including any matching side chains."""
        models = []
        for i, pose in enumerate(self.poses, 1):
            model = self.ligand.model(pose.coords, i, pose.affinity, pose.rmsd_lower,
                                      pose.rmsd_upper, cnn_score=pose.cnn_score,
                                      cnn_affinity=pose.cnn_affinity)
            if self.flex is not None:
                model = model.removesuffix("ENDMDL\n") + self.flex.model(pose.flex_coords) + "ENDMDL\n"
            models.append(model)
        text = "".join(models)
        if self.scoring is not None:
            text = f"REMARK SHOAL SCORING: {self.scoring}\n" + text
        with open_output(path, overwrite=overwrite) as stream:
            stream.write(text)


@dataclass
class _Candidates:
    """Hold pose states and scores on the host and optional coordinates on the device."""

    states: np.ndarray
    scores: np.ndarray
    positions: object | None
    atoms: int
    coords: np.ndarray | None = None


def _compute_api(backend):
    """Select the GPU API and load CUDA dependencies only when requested."""
    if backend == "opencl":
        return cl
    if backend == "cuda":
        try:
            from . import _cuda_backend
        except ImportError as exc:
            setup = (
                "Run the bundled Shoal executable with install-cuda to set up CUDA on Windows or Linux x86-64."
                if getattr(sys, "frozen", False)
                else 'Install the CUDA dependencies with pip install ".[cuda]".'
            )
            raise RuntimeError(setup) from exc
        return _cuda_backend
    raise ValueError(f"Unknown GPU backend {backend!r}")


def devices(backend="opencl"):
    """List GPUs exposed by the selected compute runtime."""
    if backend != "opencl":
        return _compute_api(backend).devices()
    try:
        return [device for platform in cl.get_platforms()
                for device in platform.get_devices(device_type=cl.device_type.ALL)
                if device.type & cl.device_type.GPU]
    except cl.LogicError as exc:
        raise RuntimeError("No OpenCL platform found. Install an OpenCL-capable GPU driver.") from exc


def _device(selector, backend="opencl"):
    """Select a GPU by index or unique name, preferring discrete hardware by default."""
    available = devices(backend)
    if selector is None and available:
        # Prefer a discrete card on systems that expose an integrated GPU too.
        return max(available, key=lambda dev: (
            not dev.host_unified_memory, dev.global_mem_size, dev.max_compute_units
        ))
    if selector is not None and str(selector).isdigit():
        index = int(selector)
        if index < len(available):
            return available[index]
    if selector is not None:
        matching = [dev for dev in available if str(selector).casefold() in dev.name.casefold()]
        if len(matching) == 1:
            return matching[0]
    raise ValueError(f"Select an available {backend} GPU with --list-devices and --device")


def _xyz(value, label):
    """Convert a coordinate triple to finite float32 values for OpenCL."""
    data = np.asarray(value, dtype=np.float32)
    if data.shape != (3,) or not np.isfinite(data).all():
        raise ValueError(f"{label} must contain three finite values")
    return data


def _tiles(receptor, origin, dims, spacing):
    """Pack receptor atom indices that may contact any point in each grid tile."""
    counts = (dims + _TILE - 1) // _TILE
    z, y, x = np.indices(tuple(counts[::-1]), dtype=np.int32)
    starts = np.column_stack((x.ravel(), y.ravel(), z.ravel())) * _TILE
    lo = origin + (starts * spacing).astype(np.float32)
    # Include the interval to the next tile for continuous-coordinate scoring.
    hi = origin + (np.minimum(starts + _TILE, dims - 1) * spacing).astype(np.float32)
    offsets = [0]
    indices = []
    for low, high in zip(lo, hi, strict=True):
        distance = np.maximum(low - receptor, receptor - high).clip(min=0)
        selected = np.flatnonzero(np.einsum("ij,ij->i", distance, distance) <= 64.001)
        indices.append(selected)
        offsets.append(offsets[-1] + len(selected))
    return counts, np.asarray(offsets, dtype=np.int32), np.concatenate(indices).astype(np.int32)


def _pack4(coords, types=None):
    """Pack XYZ positions and optional atom types into OpenCL float4 records."""
    result = np.zeros((len(coords), 4), dtype=np.float32)
    result[:, :3] = coords
    if types is not None:
        result[:, 3] = types
    return result


def _ligand_arrays(ligand, scoring="vina"):
    """Pack centered ligand coordinates, torsion masks, and flattened scoring pairs."""
    words = max(1, (len(ligand.axes) + 31) // 32)
    membership = np.zeros((words, len(ligand.coords)), dtype=np.uint32)
    for j, mask in enumerate(ligand.affected):
        membership[j // 32, mask] |= np.uint32(1 << (j % 32))
    unit_axes = ligand.coords[ligand.axes[:, 1]] - ligand.coords[ligand.axes[:, 0]]
    unit_axes /= np.linalg.norm(unit_axes, axis=1, keepdims=True)
    types, pairs, charges = ligand.types, ligand.peers, None
    if scoring == "ad4":
        types, pairs, charges = ligand.ad4.types, ligand.ad4.peers, ligand.ad4.charges
    elif scoring == "dkoes_scoring":
        types, charges = ligand.smina.types, ligand.smina.charges
    offsets = np.cumsum([0, *(len(row) for row in pairs)], dtype=np.int32)
    peers = np.asarray([index for row in pairs for index in row], dtype=np.int32)
    if isinstance(ligand, FlexibleJob):
        # Side-chain atoms are already in the receptor's coordinate frame.
        coords = ligand.coords.copy()
        coords[:len(ligand.ligand.coords)] -= ligand.pivot
    else:
        coords = ligand.coords - ligand.pivot
    buffers = (_pack4(coords, types), membership.ravel(),
               ligand.axes, _pack4(unit_axes), offsets, peers)
    return (*buffers, charges) if charges is not None else buffers


def _random_states(rng, count, center, size, torsions):
    """Draw translations in the search box, unit rotations, and torsion angles."""
    # A pose stores a translation, a four-component rotation, and torsion angles.
    states = np.empty((count, 7 + torsions), dtype=np.float32)
    states[:, :3] = rng.uniform(-0.5, 0.5, (count, 3)) * size + center
    rotation = rng.normal(size=(count, 4))
    states[:, 3:7] = rotation / np.linalg.norm(rotation, axis=1, keepdims=True)
    states[:, 7:] = rng.uniform(-np.pi, np.pi, (count, torsions))
    return states


def _mutate(rng, states, radius, angle):
    """Perturb retained states in place using translation and angle scales."""
    states[:, :3] += rng.normal(0, radius, (len(states), 3))
    axis = rng.normal(size=(len(states), 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    half = rng.normal(0, angle / 2, (len(states), 1))
    v, w = axis * np.sin(half), np.cos(half)
    old_axis, old_w = states[:, 3:6], states[:, 6:7]
    xyz = w * old_axis + old_w * v + np.cross(v, old_axis)
    scalar = w * old_w - np.sum(v * old_axis, axis=1, keepdims=True)
    states[:, 3:7] = np.concatenate((xyz, scalar), axis=1)
    if states.shape[1] > 7:
        changes = rng.random(states[:, 7:].shape) < 0.36
        states[:, 7:] += rng.normal(0, 2 * angle, changes.shape) * changes


def _unique(scores, coords, heavy, count, rmsd, elements=None):
    """Keep candidates in score order subject to a ligand heavy-atom RMSD cutoff."""
    chosen = []
    xyz = coords[:, heavy, :3]
    for i in np.argsort(scores, kind="stable"):
        if chosen:
            squared = np.square(xyz[chosen] - xyz[i]).sum(axis=2).mean(axis=1)
            if np.any(squared < rmsd * rmsd):
                continue
            if elements is not None:
                if any(_rmsd(xyz[j], xyz[i], elements)[0] < rmsd for j in chosen):
                    continue
        chosen.append(i)
        if len(chosen) == count:
            break
    return np.asarray(chosen, dtype=np.intp)


def _rmsd(reference, xyz, elements):
    """Return element-matched lower and atom-order upper RMSD bounds without alignment."""
    upper = float(np.sqrt(np.square(reference - xyz).sum(axis=1).mean()))
    squared = np.square(reference[:, None, :] - xyz[None, :, :]).sum(axis=2)
    squared[elements[:, None] != elements[None, :]] = np.inf
    lower = float(np.sqrt(max(squared.min(axis=0).mean(), squared.min(axis=1).mean())))
    return lower, upper


def _scout_survivors(candidates, finalists):
    """Keep low-energy poses and a spread across the remaining score ranks."""
    size = len(candidates.states)
    keep = min(size, max(finalists, (size + 1) // 2))
    if keep == size:
        return candidates.states
    explore = keep // 4
    elite = keep - explore
    order = np.argsort(candidates.scores.sum(axis=1), kind="stable")
    lower_ranks = np.linspace(elite, size - 1, explore, dtype=np.intp)
    return candidates.states[order[np.concatenate((np.arange(elite), lower_ranks))]]


class DockingSession:
    """Dock prepared ligands with reusable maps on one OpenCL queue.

    Pass a receptor PDBQT path and a box center and size in ångströms for
    receptor-based scoring. For AutoDock4, the maps prefix provides geometry
    and interaction grids. Supply flex for a paired flexible side-chain PDBQT.
    Reuse the session across ligands for the same receptor and box.
    """

    def __init__(self, receptor=None, center=None, size=None, spacing=None, device=None, *,
                 kernel_variant="ranked", profile=False, shapes=True, sort_batches=True,
                 batched_select=True, warp_reduce=False, scoring="vina", vina_weights=None,
                 maps=None, flex=None, backend="opencl", _map_storage=None):
        """Validate inputs and initialize the GPU program, receptor buffers, and maps."""
        start = time.perf_counter()
        self._api = _compute_api(backend)
        if _map_storage is not None and backend != "opencl":
            raise ValueError("Cross-process receptor-map sharing is available on OpenCL")
        if scoring not in SCORING_FUNCTIONS:
            raise ValueError(f"Unknown scoring function {scoring!r}")
        self.scoring = scoring
        self._autogrid = None
        self._flex = None
        self._smina_solvation = scoring == "dkoes_scoring"
        if vina_weights is not None:
            if scoring != "vina":
                raise ValueError("Custom Vina weights require Vina scoring")
            weights = tuple(float(value) for value in vina_weights)
            if len(weights) != len(_VINA_WEIGHT_NAMES) or not all(
                    abs(value) <= np.finfo(np.float32).max for value in weights):
                raise ValueError("Supply five finite Vina contact weights")
        else:
            weights = ()
        self._scoring_label = scoring if scoring != "vina" else None
        if weights:
            self._scoring_label = "vina weights " + " ".join(f"{value:g}" for value in weights)

        if scoring == "ad4":
            if maps is None or any(value is not None for value in (receptor, center, size, spacing)):
                raise ValueError("AutoDock4 requires AutoGrid maps in place of a receptor and box")
            self._autogrid = AutoGrid(maps)
            spacing, elements, center = self._autogrid.geometry
            self.center = _xyz(center, "center")
            cells = np.asarray(elements, dtype=np.float64)
            self.size = (cells * spacing).astype(np.float32)
        else:
            if maps is not None or receptor is None:
                raise ValueError(f"{scoring} requires a PDBQT receptor and box")
            self.center, self.size = _xyz(center, "center"), _xyz(size, "size")
            spacing = 0.375 if spacing is None else spacing
            if np.any(self.size <= 0) or not (0.15 <= spacing <= 1.0):
                raise ValueError("Box sizes must be positive and spacing must be between 0.15 and 1 Å")
            cells = np.ceil(self.size.astype(np.float64) / spacing)
        if not np.isfinite(cells).all() or np.any(cells > 300) or np.prod(cells + 1) > 8_000_000:
            raise ValueError("Grid too large for this implementation")
        dims = cells.astype(np.int32) + 1
        self.spacing = np.float32(spacing)
        origin = self.center - (dims - 1).astype(np.float32) * self.spacing / 2
        self._origin = cl.cltypes.make_float4(*origin, 0.0)
        self._dims = cl.cltypes.make_int4(*dims, int(np.prod(dims)))
        self.device = _device(device, backend)
        if self.device.max_work_group_size < _TILE_LANES:
            raise ValueError(f"{self.device.name} cannot run {_TILE_LANES}-lane grid workgroups")
        if kernel_variant not in _VARIANTS:
            raise ValueError(f"Unknown kernel variant {kernel_variant!r}")
        self.kernel_variant = kernel_variant
        self._queue_properties = cl.command_queue_properties.PROFILING_ENABLE if profile else 0
        self._gpu_seconds = {} if profile else None
        self.context = self._api.Context([self.device])
        self.queue = self._api.CommandQueue(self.context, properties=self._queue_properties)
        self._source = Path(__file__).with_name("docking.cl").read_text(encoding="utf-8")
        self._build_options = ["-cl-std=CL1.2"]
        if scoring != "vina":
            self._build_options.append(f"-DSHOAL_{scoring.upper()}")
        if flex is not None:
            self._build_options.append("-DSHOAL_FLEX")
        self._build_options.extend(f"-DVINA_{name}={value:.9e}f"
                                   for name, value in zip(_VINA_WEIGHT_NAMES, weights))
        if warp_reduce:
            if self.device.vendor_id != 0x10DE:
                raise ValueError("Warp reduction requires an NVIDIA GPU")
            self._build_options.append("-DSHOAL_WARP_REDUCE")
        self.program = self._api.Program(
            self.context, _batch_source(self._source)).build(options=self._build_options)
        # Programs are shareable between queues; bound kernels are not.
        self._programs = {_SHAPES[-1]: self.program}
        self._kernels = {}
        self.shapes = shapes
        self.sort_batches = sort_batches
        self.batched_select = batched_select
        self._map_kernel = self.program.make_maps
        self._cluster_kernel = self.program.pose_conflicts if kernel_variant != "baseline" else None
        self._ranked = kernel_variant == "ranked"
        # Ranking on the device needs wider workgroups than the grid kernel.
        self._rank_on_gpu = self._ranked and self.device.max_work_group_size >= _RANK_LANES
        # A sub-buffer per ligand needs the device's base address alignment.
        self.alignment = max(1, self.device.mem_base_addr_align // 128)
        if self._ranked:
            self._compare_poses = self.program.compare_poses
            self._keep_poses = self.program.keep_poses
        if self._rank_on_gpu:
            self._rank_blocks = self.program.rank_blocks
            self._merge_ranks = self.program.merge_ranks
        compiled = time.perf_counter()

        self._receptor_charges = ()
        self._flex_buffers = ()
        if self._autogrid:
            # The AD4 kernel uses interactions from the supplied grids.
            self._tiles = cl.cltypes.make_int4(0, 0, 0, 0)
            self._receptor = self._tile_offsets = self._tile_atoms = None
            if flex is not None:
                self._flex = read_flexible_receptor(None, flex, scoring=scoring)
                movable = self._flex.affected.any(axis=0)
                self._flex_map_types = np.unique(self._flex.ad4_types[movable])
                self._autogrid.require(self._flex_map_types)
                self._flex_buffers = (self._read_buffer(movable.astype(np.uint8)),)
        else:
            if flex is not None:
                self._flex = read_flexible_receptor(receptor, flex, scoring=scoring)
                loaded = self._flex.rigid
                rows = self._flex.rigid_neighbors
                offsets = np.cumsum([0, *(len(row) for row in rows)], dtype=np.int32)
                partners = np.asarray([atom for row in rows for atom in row], dtype=np.int32)
                self._flex_buffers = (self._read_buffer(offsets), self._read_buffer(partners))
            else:
                loaded = read_receptor(receptor, smina_solvation=self._smina_solvation)
            upper = origin + (dims - 1) * self.spacing
            distance = np.maximum(origin - loaded.coords, loaded.coords - upper).clip(min=0)
            keep = np.einsum("ij,ij->i", distance, distance) <= 64.001
            if not np.any(keep):
                raise ValueError("The search box is more than 8 Å from every receptor heavy atom")
            if self._flex:
                # Side chains can reach rigid atoms beyond the ligand grid.
                keep[:] = True
            coords, types = loaded.coords[keep], loaded.types[keep]
            tiles, offsets, atom_ids = _tiles(coords, origin, dims, self.spacing)
            self._tiles = cl.cltypes.make_int4(*tiles, int(np.prod(tiles)))
            self._receptor = self._read_buffer(_pack4(coords, types))
            self._tile_offsets = self._read_buffer(offsets)
            self._tile_atoms = self._read_buffer(atom_ids)
            if self._smina_solvation:
                self._receptor_charges = (self._read_buffer(loaded.charges[keep]),)
        self._map_count = len(MAP_TYPES) if self._autogrid else _N_TYPES
        if self._smina_solvation:
            self._map_count = SMINA_CHARGE_MAP + 1
        memory = int(np.prod(dims)) * self._map_count * np.dtype(np.float32).itemsize
        if memory > self.device.max_mem_alloc_size:
            raise ValueError("Receptor map allocation exceeds the device's allocation limit")
        self._maps = (self._api.Buffer(self.context, cl.mem_flags.READ_WRITE, size=memory)
                      if _map_storage is None else _map_storage(self, memory))
        self._mapped = set()
        self.setup_seconds = {"context_and_program": compiled - start,
                              "receptor_and_tiles": time.perf_counter() - compiled}

    def _shape_for(self, atoms, torsions):
        """Pick the smallest built kernel shape that still holds this ligand."""
        shapes = _SHAPES if self.shapes else _SHAPES[-1:]
        if self._flex:
            shapes += _FLEX_SHAPES
        for shape in shapes:
            if atoms <= shape[0] and torsions <= shape[1]:
                return shape
        raise ValueError(f"A ligand with {atoms} atoms and {torsions} torsions is outside "
                         f"the supported {shapes[-1][0]}-atom, {shapes[-1][1]}-torsion limit")

    def _kernels_for(self, shape):
        """Return this queue's relaxation kernels for one shape, building on demand."""
        if shape not in self._kernels:
            program = self._programs.get(shape)
            if program is None:
                largest = _SHAPES[-1]
                source = self._source.replace(f"#define MAX_ATOMS {largest[0]}",
                                              f"#define MAX_ATOMS {shape[0]}")
                source = source.replace(f"#define MAX_TORSIONS {largest[1]}",
                                        f"#define MAX_TORSIONS {shape[1]}")
                if source == self._source:
                    raise RuntimeError("Expected the shape constants in the OpenCL source")
                program = self._api.Program(self.context,
                                     _batch_source(source)).build(options=self._build_options)
                self._programs[shape] = program
            self._kernels[shape] = (self._api.Kernel(program, "relax"),
                                    self._api.Kernel(program, "relax_batch"))
        return self._kernels[shape]

    def scratch_bytes(self, shape=None):
        """On-chip bytes one workgroup reserves, which bounds concurrent poses."""
        relax, _ = self._kernels_for(shape or _SHAPES[-1])
        return int(relax.get_work_group_info(cl.kernel_work_group_info.LOCAL_MEM_SIZE,
                                             self.device))

    def _read_buffer(self, array):
        """Upload contiguous data to a read-only buffer, padding empty arrays."""
        array = np.ascontiguousarray(array)
        if not array.size:
            array = np.zeros(1, dtype=array.dtype)
        return self._api.Buffer(self.context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                         hostbuf=array)

    def _record_event(self, phase, event):
        """Accumulate elapsed GPU time by phase when profiling is enabled."""
        if self._gpu_seconds is not None:
            seconds = (event.profile.end - event.profile.start) * 1e-9
            self._gpu_seconds[phase] = self._gpu_seconds.get(phase, 0.0) + seconds

    def prepare_maps(self, types=None):
        """Build or upload missing maps for the given atom types, or all available types."""
        if types is None:
            types = self._autogrid.available if self._autogrid else range(self._map_count)
        requested = set(types)
        if any(t < 0 or t >= self._map_count for t in requested):
            raise ValueError("Invalid scoring atom type")
        if self._autogrid:
            requested.update(self._autogrid.auxiliary)
            self._autogrid.require(requested)
        elif self._smina_solvation:
            requested.add(SMINA_CHARGE_MAP)
        missing = sorted(requested - self._mapped)
        if missing and self._maps.flags & cl.mem_flags.READ_ONLY:
            raise RuntimeError("A required atom type is missing from the shared receptor maps")
        if self._autogrid:
            for index in missing:
                values = self._autogrid.read(index)
                event = self._api.enqueue_copy(self.queue, self._maps, values,
                                        dst_offset=index * values.nbytes)
                event.wait()
                self._record_event("gpu_maps", event)
                self._mapped.add(index)
        elif missing:
            event = self._map_kernel(
                self.queue, (_TILE_LANES, int(self._tiles["w"]), len(missing)),
                (_TILE_LANES, 1, 1), self._receptor, self._tile_offsets, self._tile_atoms,
                self._maps, self._read_buffer(np.asarray(missing, dtype=np.int32)),
                self._origin, self.spacing, self._dims, self._tiles, *self._receptor_charges
            )
            event.wait()
            self._record_event("gpu_maps", event)
            self._mapped.update(missing)

    def fork_queue(self):
        """Give another host thread its own queue over the same GPU receptor maps."""
        if self._api is not cl:
            raise ValueError("Shared-map queues are available on OpenCL")
        self.prepare_maps()
        worker = copy(self)
        worker.queue = self._api.CommandQueue(self.context, properties=self._queue_properties)
        # Kernel argument binding is mutable. Each queue needs its own handles.
        worker._map_kernel = self._api.Kernel(self.program, "make_maps")
        # Programs are shared; this queue binds its own kernels, built on demand.
        worker._kernels = {}
        if self._cluster_kernel is not None:
            worker._cluster_kernel = self._api.Kernel(self.program, "pose_conflicts")
        if self._ranked:
            worker._compare_poses = self._api.Kernel(self.program, "compare_poses")
            worker._keep_poses = self._api.Kernel(self.program, "keep_poses")
            if self._rank_on_gpu:
                worker._rank_blocks = self._api.Kernel(self.program, "rank_blocks")
                worker._merge_ranks = self._api.Kernel(self.program, "merge_ranks")
        worker._mapped = self._mapped.copy()
        worker._gpu_seconds = {} if self._gpu_seconds is not None else None
        return worker

    def prepare_ligand(self, ligand):
        """Load a PDBQT path or adapt a parsed ligand to this session's scoring."""
        if isinstance(ligand, FlexibleJob):
            if ligand.receptor is self._flex:
                return ligand
            ligand = ligand.ligand
        ligand = ligand if isinstance(ligand, Ligand) else read_ligand(ligand)
        if self._autogrid:
            ligand = prepare_ad4(ligand)
            self._autogrid.require(ligand.ad4.types)
        elif self.scoring in _SMINA_AFFINITY:
            ligand = prepare_smina(ligand, solvation=self._smina_solvation)
        if self._flex:
            ligand = join_ligand(ligand, self._flex)
        return ligand

    def _types_for_maps(self, ligand):
        """Identify the atom types that need grid lookups for the active scorer."""
        if self._autogrid:
            if self._flex:
                return np.concatenate((ligand.ligand.ad4.types, self._flex_map_types))
            return ligand.ad4.types
        types = ligand.smina.types if self._smina_solvation else ligand.types
        if self._flex:
            types = types[:len(ligand.ligand.coords)]
        return types[types >= 0]

    def _heavy_atoms(self, ligand):
        """Select ligand heavy atoms for pose comparison, excluding receptor atoms."""
        heavy = ligand.types >= 0
        if self._flex:
            heavy[len(ligand.ligand.coords):] = False
        return heavy

    def _initial_states(self, rng, count, ligand):
        """Seed pose populations, keeping the input side chains in half the flexible starts."""
        states = _random_states(rng, count, self.center, self.size, len(ligand.axes))
        if self._flex:
            # Include the supplied receptor conformation among diverse starts.
            states[:(count + 1) // 2, 7 + len(ligand.ligand.axes):] = 0
        return states

    def _ligand_buffers(self, ligand):
        """Upload one job's packed geometry, torsions, and scoring data."""
        arrays = _ligand_arrays(ligand, self.scoring)
        return tuple(self._read_buffer(array) for array in arrays)

    def _batch_buffers(self, ligands):
        """Pack several ligands end to end. Job descriptors carry the offsets."""
        arrays = zip(*(_ligand_arrays(ligand, self.scoring) for ligand in ligands), strict=True)
        return tuple(self._read_buffer(np.concatenate(parts)) for parts in arrays)

    def _relax(self, initial, ligand, buffers, iterations, rate, exact=False, *, coordinates=True):
        """Run one ligand's pose relaxation and optionally retain coordinates on the GPU."""
        states = np.empty_like(initial, order="C")
        scores = np.empty((len(initial), 2), dtype=np.float32)
        atoms = len(ligand.coords)
        input_buffer = self._read_buffer(initial)
        state_buffer = self._api.Buffer(self.context, cl.mem_flags.WRITE_ONLY, size=states.nbytes)
        score_buffer = self._api.Buffer(self.context, cl.mem_flags.WRITE_ONLY, size=scores.nbytes)
        positions = (self._api.Buffer(self.context, cl.mem_flags.READ_WRITE, size=len(initial) * atoms * 16)
                     if coordinates else None)

        # Limit each launch on display GPUs. Chunks write disjoint slices of
        # one candidate buffer, with global pose indices for later selection.
        limit = 256 if exact else _POSES_PER_LAUNCH
        kernel, _ = self._kernels_for(self._shape_for(atoms, len(ligand.axes)))
        topology = (np.int32(atoms), np.int32(len(ligand.axes)))
        if self._flex:
            topology += (np.int32(len(ligand.ligand.coords)),)
        launches = []
        for offset in range(0, len(initial), limit):
            count = min(limit, len(initial) - offset)
            launches.append(kernel(
                self.queue, (count * _WIDTH,), (_WIDTH,),
                input_buffer, state_buffer, score_buffer, positions, *buffers, self._maps,
                self._receptor, self._tile_offsets, self._tile_atoms, *self._receptor_charges,
                *self._flex_buffers,
                self._origin, np.float32(1 / self.spacing), self._dims, self._tiles,
                *topology, np.int32(iterations),
                np.float32(rate), np.int32(exact), np.int32(offset)
            ))
        self._download(states, state_buffer)
        self._download(scores, score_buffer)
        for event in launches:
            self._record_event("gpu_refine" if exact else "gpu_search", event)
        if not np.isfinite(scores).all():
            raise RuntimeError("GPU search produced a non-finite score")
        candidates = _Candidates(states, scores, positions, atoms)
        if coordinates and (exact or self._cluster_kernel is None):
            self._coordinates(candidates)
        return candidates

    def _relax_many(self, initials, ligands, buffers, iterations, rate, exact=False, *, coordinates=True):
        """Relax poses from several ligands in one two-dimensional launch.

        The grid's first dimension indexes poses and the second indexes jobs, so
        short ligands no longer leave the device idle between launches.
        """
        jobs = []
        atoms_so_far = torsions_so_far = peers_so_far = membership_so_far = 0
        states_so_far = poses_so_far = coords_so_far = 0
        for job, (initial, ligand) in enumerate(zip(initials, ligands, strict=True)):
            count, atoms, torsions = len(initial), len(ligand.coords), len(ligand.axes)
            jobs.append([atoms, torsions, count, states_so_far, poses_so_far, coords_so_far,
                         atoms_so_far, torsions_so_far, atoms_so_far + job, peers_so_far])
            if self._flex:
                jobs[-1].extend((len(ligand.ligand.coords), membership_so_far))
                membership_so_far += atoms * max(1, (torsions + 31) // 32)
            poses_so_far += count
            states_so_far += initial.size
            coords_so_far += count * atoms
            # Selection reads each ligand's coordinates through a GPU sub-buffer.
            coords_so_far = (coords_so_far + self.alignment - 1) // self.alignment * self.alignment
            atoms_so_far += atoms
            torsions_so_far += torsions
            scored = ligand.ad4 if self._autogrid else ligand
            peers_so_far += sum(map(len, scored.peers))
        states = np.empty(states_so_far, dtype=np.float32)
        scores = np.empty((poses_so_far, 2), dtype=np.float32)
        input_buffer = self._read_buffer(np.concatenate([state.ravel() for state in initials]))
        state_buffer = self._api.Buffer(self.context, cl.mem_flags.WRITE_ONLY, size=states.nbytes)
        score_buffer = self._api.Buffer(self.context, cl.mem_flags.WRITE_ONLY, size=scores.nbytes)
        positions = (self._api.Buffer(self.context, cl.mem_flags.READ_WRITE, size=coords_so_far * 16)
                     if coordinates else None)
        metadata = self._read_buffer(np.asarray(jobs, dtype=np.int32))

        # Keep the per-launch workgroup cap of the single-ligand path across the batch.
        limit = (256 if exact else _POSES_PER_LAUNCH) // len(jobs)
        if limit < 1:
            raise ValueError("Too many ligands for one batched launch")
        # One launch covers the whole batch, so it needs the batch's largest shape.
        _, kernel = self._kernels_for(self._shape_for(max(job[0] for job in jobs),
                                                      max(job[1] for job in jobs)))
        longest = max(job[2] for job in jobs)
        launches = []
        for offset in range(0, longest, limit):
            count = min(limit, longest - offset)
            launches.append(kernel(
                self.queue, (count * _WIDTH, len(jobs)), (_WIDTH, 1),
                input_buffer, state_buffer, score_buffer, positions, *buffers, self._maps,
                self._receptor, self._tile_offsets, self._tile_atoms, *self._receptor_charges,
                *self._flex_buffers,
                self._origin, np.float32(1 / self.spacing), self._dims, self._tiles,
                np.int32(iterations), np.float32(rate), np.int32(exact), np.int32(offset), metadata
            ))
        self._download(states, state_buffer)
        self._download(scores, score_buffer)
        for event in launches:
            self._record_event("gpu_refine" if exact else "gpu_search", event)
        if not np.isfinite(scores).all():
            raise RuntimeError("GPU search produced a non-finite score")
        candidates = []
        for atoms, torsions, count, state, pose, coord, *_ in jobs:
            candidates.append(_Candidates(
                states[state:state + count * (7 + torsions)].reshape(count, 7 + torsions),
                scores[pose:pose + count],
                positions.get_sub_region(coord * 16, count * atoms * 16) if coordinates else None,
                atoms,
            ))
        return candidates

    def _search_poses(self, initial, ligand, buffers, search, rate):
        """Relax one pose population, with an optional short pass to select survivors."""
        if search.staged and search.steps >= 2 and len(initial) > search.finalists:
            short_steps = max(1, search.steps // 4)
            scout = self._relax(initial, ligand, buffers, short_steps, rate, coordinates=False)
            survivors = _scout_survivors(scout, search.finalists)
            return self._relax(survivors, ligand, buffers, search.steps - short_steps, rate * 0.65)
        return self._relax(initial, ligand, buffers, search.steps, rate)

    def _search_batch(self, initial, ligands, buffers, search, rate):
        """Apply the search policy to batched pose populations with per-ligand selection."""
        if search.staged and search.steps >= 2 and max(map(len, initial)) > search.finalists:
            short_steps = max(1, search.steps // 4)
            scouts = self._relax_many(initial, ligands, buffers, short_steps, rate, coordinates=False)
            survivors = [_scout_survivors(scout, search.finalists) for scout in scouts]
            return self._relax_many(survivors, ligands, buffers, search.steps - short_steps, rate * 0.65)
        return self._relax_many(initial, ligands, buffers, search.steps, rate)

    def _download(self, destination, buffer):
        """Copy data from the GPU and record the transfer under profiling."""
        event = self._api.enqueue_copy(self.queue, destination, buffer)
        self._record_event("gpu_download", event)

    def _coordinates(self, candidates):
        """Download and cache candidate coordinates on first use."""
        if candidates.coords is None:
            coords = np.empty((len(candidates.states), candidates.atoms, 4), dtype=np.float32)
            self._download(coords, candidates.positions)
            if not np.isfinite(coords).all():
                raise RuntimeError("GPU search produced a non-finite coordinate")
            candidates.coords = coords
        return candidates.coords

    def _select(self, candidates, heavy, count, rmsd):
        """Choose distinct candidates using the configured CPU or GPU filter."""
        t0 = time.perf_counter() if self._gpu_seconds is not None else None
        scores = candidates.scores.sum(axis=1)
        if self._cluster_kernel is None:
            chosen = _unique(scores, self._coordinates(candidates), heavy, count, rmsd)
        elif self._ranked and count <= _SELECT_LIMIT:
            chosen = self._select_ranked(candidates, scores, heavy, count, rmsd)
        else:
            chosen = self._select_on_gpu(candidates, scores, heavy, count, rmsd)
        if t0 is not None:
            self._gpu_seconds["cluster"] = self._gpu_seconds.get("cluster", 0.0) + time.perf_counter() - t0
        return chosen

    def _select_on_gpu(self, candidates, scores, heavy, count, rmsd):
        """Check pose overlap on the GPU and choose distinct poses on the host."""
        order = np.argsort(scores, kind="stable").astype(np.int32)
        heavy_atoms = np.flatnonzero(heavy).astype(np.int32)
        order_buffer = self._read_buffer(order)
        heavy_buffer = self._read_buffer(heavy_atoms)
        cutoff = rmsd * rmsd
        squared_cutoff = np.float32(cutoff * len(heavy_atoms))
        tolerance = np.float32(1e-4 * squared_cutoff)
        chosen = []
        for start in range(0, len(order), _CLUSTER_WINDOW):
            current = order[start:start + _CLUSTER_WINDOW]
            previous = len(chosen)
            flags = np.empty((len(current), previous + len(current)), dtype=np.uint8)
            output = self._api.Buffer(self.context, cl.mem_flags.WRITE_ONLY, size=flags.nbytes)
            event = self._cluster_kernel(
                self.queue, (flags.shape[1], flags.shape[0]), None,
                candidates.positions, heavy_buffer, order_buffer,
                self._read_buffer(np.asarray(chosen, dtype=np.int32)), output,
                np.int32(candidates.atoms), np.int32(len(heavy_atoms)), np.int32(previous),
                np.int32(flags.shape[0]), np.int32(flags.shape[1]), np.int32(start),
                squared_cutoff, tolerance
            )
            self._download(flags, output)
            self._record_event("gpu_cluster", event)

            # A float32 tie can be sensitive to summation order. Use the old
            # NumPy predicate for these individual pairs.
            rows, cols = np.nonzero(flags == 2)
            if rows.size:
                coords = self._coordinates(candidates)
                reference = np.concatenate((np.asarray(chosen, dtype=np.int32), current))
                for row, col in zip(rows, cols, strict=True):
                    a = coords[current[row], heavy, :3]
                    b = coords[reference[col], heavy, :3]
                    squared = np.square(a - b).sum(axis=1).mean(keepdims=True)
                    flags[row, col] = (squared < cutoff)[0]

            # Each row is a bitset of pose pairs the GPU ruled too close.
            # Greedy selection keeps the original stable order of the scores.
            taken = (1 << previous) - 1
            packed = np.packbits(flags, axis=1, bitorder="little")
            for row, bits in enumerate(packed):
                if int.from_bytes(bits, "little") & taken:
                    continue
                chosen.append(int(current[row]))
                taken |= 1 << (previous + row)
                if len(chosen) == count:
                    return np.asarray(chosen, dtype=np.intp)
        return np.asarray(chosen, dtype=np.intp)

    def _device_order(self, scores):
        """Sort pose scores on the device, breaking ties by original pose index."""
        blocks = 1 << ((len(scores) - 1) // _RANK_BLOCK).bit_length()
        padded = blocks * _RANK_BLOCK
        first = self._api.Buffer(self.context, cl.mem_flags.READ_WRITE, size=padded * 8)
        events = [self._rank_blocks(self.queue, (blocks * _RANK_LANES,), (_RANK_LANES,),
                                    self._read_buffer(scores), first, np.int32(len(scores)))]
        if blocks > 1:
            second = self._api.Buffer(self.context, cl.mem_flags.READ_WRITE, size=padded * 8)
            width = _RANK_BLOCK
            while width < padded:
                events.append(self._merge_ranks(self.queue, (padded,), None, first, second,
                                                np.int32(width)))
                first, second = second, first
                width *= 2
        return first, events

    def _select_window(self, candidates, order, heavy_buffer, heavy_atoms, selection,
                       count, rows, start, cutoff, tolerance, base=0):
        """Enqueue one window of comparisons and its ordered walk, without waiting."""
        words = (rows + 31) // 32
        pivots = (rows + count + 3) // 4 * 4
        conflicts = self._api.Buffer(self.context, cl.mem_flags.READ_WRITE, size=pivots * words * 8)
        return (
            self._compare_poses(
                self.queue, (words * 32, pivots), (32, 4), candidates.positions, heavy_buffer,
                order, selection, conflicts, np.int32(candidates.atoms), np.int32(heavy_atoms),
                np.int32(rows), np.int32(words), np.int32(start), cutoff, tolerance,
                np.int32(base)),
            self._keep_poses(
                self.queue, (1,), (1,), conflicts, order, selection, np.int32(rows),
                np.int32(words), np.int32(start), np.int32(count), np.int32(base)),
        )

    def _select_many(self, batch, heavy, count, rmsd):
        """Select for a whole batch, waiting once instead of once per ligand.

        Each ligand's first window is enqueued back to back and read back in a
        single transfer. Only the ligands that window did not settle pay for a
        round trip of their own, which keeps the result identical to selecting
        them one at a time.
        """
        t0 = time.perf_counter() if self._gpu_seconds is not None else None
        scores = [candidates.scores.sum(axis=1) for candidates in batch]
        if (not self.batched_select or self._cluster_kernel is None or not self._ranked
                or count > _SELECT_LIMIT):
            chosen = [self._select(candidates, mask, count, rmsd)
                      for candidates, mask in zip(batch, heavy, strict=True)]
            if t0 is not None:
                self._gpu_seconds["cluster"] = self._gpu_seconds.get("cluster", 0.0)
            return chosen

        stride = count + 2
        selected = np.zeros((len(batch), stride), dtype=np.int32)
        selection = self._api.Buffer(self.context, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR,
                              hostbuf=selected)
        state, events = [], []
        for job, mask in enumerate(heavy):
            if self._rank_on_gpu:
                order, ranking = self._device_order(scores[job])
                events.extend(ranking)
            else:
                order = self._read_buffer(np.argsort(scores[job], kind="stable").astype(np.uint64))
            heavy_atoms = np.flatnonzero(mask).astype(np.int32)
            cutoff = np.float32(rmsd * rmsd * len(heavy_atoms))
            state.append({"order": order, "heavy": self._read_buffer(heavy_atoms),
                          "atoms": len(heavy_atoms), "cutoff": cutoff, "start": 0})

        # Advance every unsettled ligand by one window per wave, so the number of
        # device round trips follows the deepest ligand, not the ligand count.
        pending = list(range(len(batch)))
        fallbacks = []
        while pending:
            for job in pending:
                item = state[job]
                start = item["start"]
                item["rows"] = min(len(scores[job]) - start, _SELECT_WINDOWS[start > 0])
                events.extend(self._select_window(
                    batch[job], item["order"], item["heavy"], item["atoms"], selection, count,
                    item["rows"], start, item["cutoff"], np.float32(1e-4 * item["cutoff"]),
                    job * stride))
            self._download(selected, selection)
            still = []
            for job in pending:
                item = state[job]
                item["start"] += item["rows"]
                if selected[job, 1]:
                    fallbacks.append(job)
                elif selected[job, 0] < count and item["start"] < len(scores[job]):
                    still.append(job)
            pending = still

        for event in events:
            self._record_event("gpu_cluster", event)
        chosen = [row[2:2 + row[0]].astype(np.intp) for row in selected]
        for job in fallbacks:
            chosen[job] = self._select_on_gpu(batch[job], scores[job], heavy[job], count, rmsd)
        if t0 is not None:
            self._gpu_seconds["cluster"] = (self._gpu_seconds.get("cluster", 0.0) +
                                            time.perf_counter() - t0)
        return chosen

    def _select_ranked(self, candidates, scores, heavy, count, rmsd):
        """Rank and apply the ordered RMSD filter without leaving the device.

        One kernel packs each pivot's rejections into bit masks, and a second
        walks them in score order. Any pair within the float32 tolerance of the
        cutoff hands the whole selection back to the host predicate.
        """
        ranking_events = []
        if self._rank_on_gpu:
            order, ranking_events = self._device_order(scores)
        else:
            order = self._read_buffer(np.argsort(scores, kind="stable").astype(np.uint64))

        heavy_atoms = np.flatnonzero(heavy).astype(np.int32)
        heavy_buffer = self._read_buffer(heavy_atoms)
        cutoff = np.float32(rmsd * rmsd * len(heavy_atoms))
        tolerance = np.float32(1e-4 * cutoff)
        selected = np.zeros(count + 2, dtype=np.int32)
        selected_buffer = self._api.Buffer(
            self.context, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=selected
        )
        selection_events = []
        start = 0
        while start < len(scores):
            rows = min(len(scores) - start, _SELECT_WINDOWS[start > 0])
            selection_events.extend(self._select_window(
                candidates, order, heavy_buffer, len(heavy_atoms), selected_buffer,
                count, rows, start, cutoff, tolerance))
            self._download(selected, selected_buffer)
            if selected[1] or selected[0] == count:
                break
            start += rows

        for event in ranking_events:
            self._record_event("gpu_rank", event)
        for event in selection_events:
            self._record_event("gpu_cluster", event)
        if selected[1]:
            if self._gpu_seconds is not None:
                self._gpu_seconds["cutoff_fallbacks"] = (
                    self._gpu_seconds.get("cutoff_fallbacks", 0) + 1
                )
            return self._select_on_gpu(candidates, scores, heavy, count, rmsd)
        return selected[2:2 + selected[0]].astype(np.intp)

    def score_input(self, ligand):
        """Score a prepared pose as-is, without search."""
        ligand = self.prepare_ligand(ligand)
        if self._autogrid:
            self.prepare_maps(np.unique(self._types_for_maps(ligand)))
        state = np.zeros((1, 7 + len(ligand.axes)), dtype=np.float32)
        state[0, :3] = ligand.pivot
        state[0, 6] = 1
        candidates = self._relax(state, ligand, self._ligand_buffers(ligand), 0, 0, exact=True)
        return self._affinity(ligand, float(candidates.scores[0, 0]))

    def _affinity(self, ligand, inter, intra=0.0, best_intra=0.0):
        """Convert refined energies to a reported affinity for the active scorer."""
        if isinstance(ligand, FlexibleJob):
            ligand = ligand.ligand
        if self._autogrid:
            return inter + 0.2983 * ligand.ad4.torsdof
        energy = inter + intra - best_intra
        if self.scoring in _SMINA_AFFINITY:
            rotor_weight, offset = _SMINA_AFFINITY[self.scoring]
            return energy + 0.02 * rotor_weight * ligand.smina.rotors ** 2 + offset
        return energy / ligand.normalization

    def _select_round_elites(self, candidates, heavy, count):
        """Choose distinct low-energy parents for the next reseeding round."""
        return self._select(candidates, heavy, count, 1.6)

    def dock(self, ligand, *, seed=42, num_modes=9, search=Search()):
        """Dock one prepared ligand and return its ranked poses and timings."""
        search = search.for_batch(1)
        if not 1 <= num_modes <= search.finalists:
            raise ValueError("num_modes must be between 1 and the number of finalists")
        if self._gpu_seconds is not None:
            self._gpu_seconds.clear()
        started = time.perf_counter()
        ligand = self.prepare_ligand(ligand)
        buffers = self._ligand_buffers(ligand)
        heavy = self._heavy_atoms(ligand)
        prepared = time.perf_counter()
        self.prepare_maps(np.unique(self._types_for_maps(ligand)))
        mapped = time.perf_counter()

        rng = np.random.default_rng(seed)
        initial = self._initial_states(rng, search.starts, ligand)
        candidates = self._search_poses(initial, ligand, buffers, search, 0.38)
        for round_number in range(search.rounds):
            elite = self._select_round_elites(candidates, heavy, search.finalists)
            count = search.starts // 2
            parents = rng.choice(elite, size=count)
            offspring = candidates.states[parents].copy()
            radius, angle = ((1.8, 0.65) if round_number % 2 == 0 else (0.9, 0.36))
            _mutate(rng, offspring, radius, angle)
            fresh = self._initial_states(rng, max(count // 8, 1), ligand)
            initial = np.concatenate((candidates.states[elite], offspring, fresh))
            candidates = self._search_poses(initial, ligand, buffers, search,
                                            0.28 if round_number == 0 else 0.22)

        final = self._select(candidates, heavy, search.finalists, 1.25)
        explored = time.perf_counter()
        refined = self._relax(candidates.states[final], ligand, buffers, search.refine_steps,
                              0.13, exact=True)
        poses = self._poses(refined, ligand, heavy, num_modes)
        finished = time.perf_counter()
        return self._result(ligand, poses, {"ligand": prepared - started, "maps": mapped - prepared,
                                           "search": explored - mapped, "refine": finished - explored,
                                           "total": finished - started, **(self._gpu_seconds or {})})

    def _result(self, ligand, poses, seconds):
        """Attach ranked poses and timings to the original ligand and optional receptor."""
        original = ligand.ligand if isinstance(ligand, FlexibleJob) else ligand
        return Result(original, poses, seconds, self._scoring_label, self._flex)

    def _poses(self, refined, ligand, heavy, num_modes):
        """Cluster the refined candidates and report them as output modes."""
        elements = _ELEMENTS[ligand.types[heavy]]
        scores, coords = refined.scores, self._coordinates(refined)
        ranking = scores[:, 0] if self._autogrid else scores.sum(axis=1)
        selected = _unique(ranking, coords, heavy, num_modes, 1.0, elements)
        best_intra = float(scores[selected[0], 1])
        reference = coords[selected[0], heavy, :3]
        ligand_atoms = len(ligand.ligand.coords) if self._flex else len(ligand.coords)
        poses = []
        for index in selected:
            inter, intra = map(float, scores[index])
            lower, upper = _rmsd(reference, coords[index, heavy, :3], elements)
            affinity = self._affinity(ligand, inter, intra, best_intra)
            sidechains = coords[index, ligand_atoms:, :3].copy() if self._flex else None
            poses.append(Pose(coords[index, :ligand_atoms, :3].copy(), affinity, inter, intra,
                              lower, upper, flex_coords=sidechains))
        return poses

    def dock_many(self, ligands, *, seeds=None, seed=42, num_modes=9, search=Search(),
                  max_jobs=_BATCH_JOBS):
        """Dock ligands in GPU batches and return one result per input in order.

        Each ligand keeps its own random stream. Supply seeds for per-ligand
        control. When staging is automatic, the effective first batch decides
        the refinement policy for the call.
        """
        if not 1 <= num_modes <= search.finalists:
            raise ValueError("num_modes must be between 1 and the number of finalists")
        if max_jobs < 1:
            raise ValueError("max_jobs must be positive")
        prepared = [self.prepare_ligand(item) for item in ligands]
        search = self.resolve_search(search, prepared, max_jobs)
        if seeds is None:
            seeds = [seed] * len(prepared)
        seeds = list(seeds)
        if len(seeds) != len(prepared):
            raise ValueError("Supply one seed per ligand")
        # A batch runs one kernel shape, so grouping similar ligands lets most
        # batches use a smaller one. Results are returned in the input order.
        order = list(range(len(prepared)))
        if self.sort_batches:
            order.sort(key=lambda index: (len(prepared[index].coords),
                                          len(prepared[index].axes)))
        ligands = [prepared[index] for index in order]
        ordered_seeds = [seeds[index] for index in order]
        results = [None] * len(prepared)
        for group in self._batch_groups(ligands, search, max_jobs):
            done = self._dock_batch(ligands[group], ordered_seeds[group], num_modes, search)
            for position, result in zip(order[group], done, strict=True):
                results[position] = result
        return results

    def resolve_search(self, search, ligands, max_jobs):
        """Use the effective first batch to choose a mode for all its sibling batches."""
        if search.staged != "auto":
            return search
        preview = ligands[:max_jobs]
        if self._flex:
            preview = [self.prepare_ligand(ligand) for ligand in preview]
        first = next(self._batch_groups(preview, search, max_jobs), slice(0))
        return search.for_batch(first.stop)

    def _batch_groups(self, ligands, search, max_jobs):
        """Split a ligand list into batches that fit one device allocation."""
        budget = min(self.device.max_mem_alloc_size, self.device.global_mem_size // 4)
        estimates = [_job_bytes(ligand, search, self.alignment, self.scoring) for ligand in ligands]
        first, live = 0, 0
        for index, required in enumerate(estimates):
            if required > budget:
                raise ValueError(f"Ligand {index + 1} needs {required / 1048576:.1f} MiB, more "
                                 f"than the {budget / 1048576:.1f} MiB batch budget")
            if index > first and (live + required > budget or index - first >= max_jobs):
                yield slice(first, index)
                first, live = index, 0
            live += required
        if ligands:
            yield slice(first, len(ligands))

    def _dock_batch(self, ligands, seeds, num_modes, search):
        """Dock a prepared batch through initial search, reseeding, and final refinement."""
        if self._gpu_seconds is not None:
            self._gpu_seconds.clear()
        started = time.perf_counter()
        buffers = self._batch_buffers(ligands)
        heavy = [self._heavy_atoms(ligand) for ligand in ligands]
        prepared = time.perf_counter()
        self.prepare_maps(np.unique(np.concatenate([self._types_for_maps(ligand) for ligand in ligands])))
        mapped = time.perf_counter()

        rngs = [np.random.default_rng(seed) for seed in seeds]
        initial = [self._initial_states(rng, search.starts, ligand)
                   for rng, ligand in zip(rngs, ligands, strict=True)]
        candidates = self._search_batch(initial, ligands, buffers, search, 0.38)
        for round_number in range(search.rounds):
            initial = []
            count = search.starts // 2
            radius, angle = (1.8, 0.65) if round_number % 2 == 0 else (0.9, 0.36)
            elites = self._select_many(candidates, heavy, search.finalists, 1.6)
            for candidate, rng, ligand, elite in zip(candidates, rngs, ligands, elites,
                                                     strict=True):
                offspring = candidate.states[rng.choice(elite, size=count)].copy()
                _mutate(rng, offspring, radius, angle)
                fresh = self._initial_states(rng, max(count // 8, 1), ligand)
                initial.append(np.concatenate((candidate.states[elite], offspring, fresh)))
            candidates = self._search_batch(initial, ligands, buffers, search,
                                            0.28 if round_number == 0 else 0.22)

        final = [candidate.states[chosen] for candidate, chosen in
                 zip(candidates, self._select_many(candidates, heavy, search.finalists, 1.25),
                     strict=True)]
        explored = time.perf_counter()
        refined = self._relax_many(final, ligands, buffers, search.refine_steps, 0.13, exact=True)
        poses = [self._poses(candidate, ligand, mask, num_modes) for candidate, ligand, mask
                 in zip(refined, ligands, heavy, strict=True)]
        finished = time.perf_counter()
        seconds = {"ligands": prepared - started, "maps": mapped - prepared,
                   "search": explored - mapped, "refine": finished - explored,
                   "total": finished - started, "jobs": len(ligands),
                   **(self._gpu_seconds or {})}
        return [self._result(ligand, modes, dict(seconds))
                for ligand, modes in zip(ligands, poses, strict=True)]
