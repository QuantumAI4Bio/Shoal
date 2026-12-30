"""Opt-in, single-host-thread CUDA pipeline for fixed rigid Vina screens.

The caller owns a normal DockingSession. Only its read-only receptor data and
compiled modules are borrowed. Each lane has its own nonblocking stream, kernel
argument bindings, memory pool, graph executables and random draw tables.
There are no imports of CUDA bindings on the OpenCL path.
"""

from collections import deque
from contextlib import ExitStack
from copy import copy
import ctypes
import time

import numpy as np

from . import _MAX_STREAMS
from ._cuda_host import supported_platform
from .engine import (
    DockingSession, Pose, _Candidates, _SHAPES, _WIDTH, _ligand_arrays, _pack4, _random_states,
)
from .structure import Ligand


# Both search policies fit their reseeded poses in the initial population allocation.
_STREAM_BUDGETS = ((256, 60), (512, 60), (1024, 60), (2048, 60), (2048, 120))
# Throughput uses fixed-length refinement and a smaller, tournament-selected population.
_THROUGHPUT_BUDGETS = ((128, 60), (256, 60), (512, 60), (1024, 60), (2048, 60), (2048, 120), (8192, 120))
_AUTO_THROUGHPUT_BUDGETS = _THROUGHPUT_BUDGETS
_THROUGHPUT_SCALES = ((2.0, 0.75), (1.4, 0.5), (1.0, 0.4))
_MAX_POSES = 32768  # Total across jobs in a single relaxation launch.
_MIB = 1 << 20
_UPLOAD_BYTES = 4 * _MIB
_MAX_ATOMS, _MAX_TORSIONS = _SHAPES[-1]
_MAX_ROW_BYTES = 4 * (3 + 3 * _MAX_ATOMS)


def _validate(session, search, seed, cap, streams, throughput=False):
    """Enforce the kernel layout and supported fixed budgets before any enqueue."""
    if not supported_platform():
        raise ValueError("CUDA streaming requires Windows or Linux x86-64")
    if not (session._resident and session.scoring == "vina" and session._flex is None
            and session._scoring_label is None and session._rank_on_gpu
            and session.batched_select and session.sort_batches and session._gpu_seconds is None
            and "-DSHOAL_WARP_REDUCE" in session._build_options):
        raise ValueError("CUDA streaming requires ranked rigid Vina with warp reduction, "
                         "sorted batches, default weights and profiling disabled")
    budgets = _THROUGHPUT_BUDGETS if throughput else _STREAM_BUDGETS
    refinement = search.rounds, search.finalists, search.refine_steps
    if (search.staged is not False or refinement != (3, 48, 54)
            or (search.starts, search.steps) not in budgets):
        raise ValueError("Unsupported CUDA stream search budget")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("CUDA streaming requires a nonnegative integer seed")
    if not (isinstance(cap, int) and 1 <= cap <= 64 and
            isinstance(streams, int) and 1 <= streams <= _MAX_STREAMS):
        raise ValueError(f"CUDA streaming requires a batch cap of 1-64 and 1-{_MAX_STREAMS} streams")


def _allocation_size(nbytes):
    """Device pool size class, shared by preflight and the stream allocator."""
    return 1 << (max(1, int(nbytes)) - 1).bit_length()


def _draw_limits(starts, throughput):
    """Bound cached device tables by 64 MiB even at the widest torsion count."""
    rows = sum(_offspring_counts(starts, throughput))
    smallest = _allocation_size(rows * 8 * 8)
    largest = _allocation_size(rows * (8 + _MAX_TORSIONS) * 8)
    entries = min(512, 64 * _MIB // largest)
    # Eviction recycles buffers only within their size class. The sum of
    # all power-of-two classes from smallest through largest is geometric.
    return entries, 2 * largest - smallest


def _lane_bytes(search, cap, throughput):
    """Upper bound for pooled device buffers across differently shaped batches."""
    starts, target = search.starts, search.finalists
    poses = cap * starts
    width = 7 + _MAX_TORSIONS
    stride = 2 + target + target * width
    # One slot per array. A slot grows monotonically, leaving at most one
    # allocation in each smaller size class until the lane is torn down.
    state = poses * width * 4
    heavy = cap * 131 * 4
    slots = (
        state, state, poses * 8, poses * _MAX_ATOMS * 16,  # Input, states, scores, coordinates.
        cap * 10 * 4, heavy, heavy, cap * _MAX_ROW_BYTES,  # Jobs, both RMSD layouts, top poses.
        cap * stride * 4, cap * max(2048, starts) * 4,  # Selection packet and order.
        cap * max((384 + target) * 12, starts) * 8, cap * 8,  # Masks/run keys and headers.
    )
    # Six aligned geometry arrays, including at most one peer per atom pair.
    geometry = cap * (_MAX_ATOMS * (24 + 4 * _MAX_ATOMS) + 24 * _MAX_TORSIONS + 4) + 6 * 16
    pooled = 2 * sum(_allocation_size(size) for size in (*slots, geometry))
    populations = sum(_allocation_size(starts * w * 4) for w in range(7, width + 1))
    entries, classes = _draw_limits(starts, throughput)
    # A pending child plan can retain up to cap tables after eviction.
    draws = (entries + cap) * classes
    # Small descriptors and the one-ligand borderline selection fallback.
    return pooled + populations + draws + 2 * _MIB


def _memory_budget(session, search, cap, streams, throughput=False):
    """Budget after map allocation. Allow headroom for modules and CUDA graphs."""
    api = session._api
    free, _ = api._checked(api.driver.cuMemGetInfo())
    budget = (free - max(256 * _MIB, free // 10)) // streams
    required = _lane_bytes(search, cap, throughput)
    if budget < required:
        raise RuntimeError(f"Insufficient free CUDA memory for {streams} streams "
                           f"({free / _MIB:.0f} MiB free, {required / _MIB:.1f} MiB required "
                           "per stream plus headroom). Reduce streams or batch size.")
    return budget


def _release_all(api, destroy, handles):
    """Try every release, including after an asynchronous CUDA failure."""
    with ExitStack() as stack:
        for handle in handles:
            stack.callback(_release, api, destroy, handle)


def _release(api, destroy, handle):
    api._checked(destroy(handle))


class _Stream:
    """Buffer/queue context borrowing the session's retained primary context.

    All frees are deferred until every stream has drained. Buffer.__del__ can
    recycle an address earlier within this stream because launches are ordered.
    """

    def __init__(self, session, budget, cap, resources, drains):
        self.api = api = session._api
        self.device = session.device
        self.activate = session.context.activate
        self.activate()
        self.modules = []
        self.free = {}
        self.budget = budget
        self.resources = resources
        driver = api.driver
        self.stream = api._checked(driver.cuStreamCreate(1))  # CU_STREAM_NON_BLOCKING
        resources.callback(_release, api, driver.cuStreamDestroy, self.stream)
        drains.callback(self.synchronize)
        resources.callback(_release_all, api, driver.cuModuleUnload, self.modules)
        # Disjoint spans prevent a readback from overwriting an in-flight upload.
        self.read_size = cap * _MAX_ROW_BYTES
        page = api._checked(driver.cuMemAllocHost(_UPLOAD_BYTES + self.read_size))
        resources.callback(_release, api, driver.cuMemFreeHost, page)
        self.page = int(page)
        self.offset = 0

    def allocate(self, nbytes):
        """Reuse the backend's power-of-two size classes within a hard lane limit."""
        self.activate()
        size = _allocation_size(nbytes)
        available = self.free.setdefault(size, [])
        if available:
            return available.pop(), size
        if size > self.budget:
            raise RuntimeError("CUDA stream memory budget exceeded. Reduce streams or batch size.")
        api = self.api
        ptr = api._checked(api.driver.cuMemAlloc(size))
        self.resources.callback(_release, api, api.driver.cuMemFree, ptr)
        self.budget -= size
        return int(ptr), size

    def synchronize(self):
        self.activate()
        self.api._checked(self.api.driver.cuStreamSynchronize(self.stream))
        self.offset = 0

    def upload(self, dest, data, offset=0):
        """Stage contiguous input in pinned memory until this stream completes."""
        data = np.ascontiguousarray(data)
        if offset < 0 or offset + data.nbytes > dest.capacity:
            raise ValueError("Invalid CUDA stream upload size")
        self.activate()
        # A batch of large, unusual ligands may fill the page with draw
        # tables or peer lists. Flush only this lane before reusing its page.
        copied = 0
        while copied < data.nbytes:
            if self.offset == _UPLOAD_BYTES:
                self.synchronize()
            size = min(_UPLOAD_BYTES - self.offset, data.nbytes - copied)
            address = self.page + self.offset
            ctypes.memmove(address, data.ctypes.data + copied, size)
            self.api._checked(self.api.driver.cuMemcpyHtoDAsync(
                dest.pointer + offset + copied, address, size, self.stream))
            self.offset = (self.offset + size + 63) & ~63
            copied += size

    def readback(self, array, source):
        """Yield to the scheduler only after enqueueing the asynchronous copy."""
        if not 0 < array.nbytes <= min(self.read_size, source.capacity):
            raise ValueError("Invalid CUDA stream readback size")
        self.activate()
        address = self.page + _UPLOAD_BYTES
        self.api._checked(self.api.driver.cuMemcpyDtoHAsync(
            address, source.pointer, array.nbytes, self.stream))
        yield
        self.synchronize()
        ctypes.memmove(array.ctypes.data, address, array.nbytes)


def stream_jobs(session, batches, search, seed, cap, streams, throughput=False):
    """Yield (group, results) for prepared (ligand, source, path) groups.

    Results correspond to the original items within a group. The caller
    requests one mode per ligand and must keep the session alive and idle.
    At a supported fixed budget, throughput=True selects a different search
    with fewer offspring and less frequent force evaluations for small ligands.
    Close the iterator on early exit to release private GPU resources promptly.
    """
    _validate(session, search, seed, cap, streams, throughput=throughput)
    session.prepare_maps()
    session.context.synchronize()
    budget = _memory_budget(session, search, cap, streams, throughput)
    # The largest shape needs no specialization. Smaller shapes are compiled
    # once for the pipeline, without modifying the normal session's caches.
    programs = {_SHAPES[-1]: session.program}
    pending = deque()
    groups = iter(batches)

    def dispatch(lane):
        for group in groups:
            if len(group) > cap:
                raise ValueError("CUDA stream group exceeds the configured batch cap")
            if group:
                # Start a replacement immediately, before waiting on another
                # stream's final copy. This enqueue must run under python -O.
                work = lane.run(group)
                try:
                    next(work)
                except StopIteration as exc:
                    raise RuntimeError("CUDA batch ended before its first readback") from exc
                pending.append((lane, group, work))
                return

    # On failure (including a failed allocation or a closed generator), wait
    # on ALL streams before destroying graphs, buffers, modules or pinned pages.
    with ExitStack() as resources, ExitStack() as graphs, ExitStack() as drains:
        lanes = []
        for _ in range(streams):
            context = _Stream(session, budget, cap, resources, drains)
            lane = _Lane(session, context, programs, search, int(seed), throughput=throughput)
            graphs.callback(_release_all, session._api, session._api.driver.cuGraphExecDestroy,
                            lane.graphs.values())
            lanes.append(lane)
        for lane in lanes:
            dispatch(lane)
        while pending:
            lane, group, work = pending.popleft()
            try:
                next(work)
            except StopIteration as done:
                results = done.value
            else:
                pending.append((lane, group, work))
                continue
            yield group, results
            dispatch(lane)


def _geometry(ligands):
    """Pack rigid geometry as six aligned arrays for one transfer.

    The parser's compact peer indices and axes are local to each ligand.
    Only the temporary indices used to calculate unit axes are batch-global.
    """
    if all(hasattr(ligand, "_fast_peers") for ligand in ligands):
        atoms = np.array([len(ligand.coords) for ligand in ligands], np.int32)
        torsions = [len(ligand.axes) for ligand in ligands]
        origins = np.cumsum(atoms, dtype=np.int32) - atoms
        xyz = np.concatenate([ligand.coords for ligand in ligands])
        pivots = np.stack([ligand.pivot for ligand in ligands])
        base = _pack4(xyz - np.repeat(pivots, atoms, axis=0),
                      np.concatenate([ligand.types for ligand in ligands]))
        axes = np.concatenate([ligand.axes for ligand in ligands])
        indices = axes + np.repeat(origins, torsions)[:, None]
        unit = xyz[indices[:, 1]] - xyz[indices[:, 0]]
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        topology = [ligand._fast_peers for ligand in ligands]
        peer_counts = [len(peers) for _, _, peers in topology]
        masks, offsets, peers = map(np.concatenate, zip(*topology, strict=True))
        chunks = base, masks, axes, _pack4(unit), offsets, peers
    else:
        # Includes mixed windows where some inputs needed the Python parser.
        arrays = [_ligand_arrays(ligand) for ligand in ligands]
        peer_counts = [len(row[-1]) for row in arrays]
        chunks = tuple(map(np.concatenate, zip(*arrays, strict=True)))

    spans = [(max(1, chunk.nbytes) + 15) & ~15 for chunk in chunks]
    block = np.empty(sum(spans), np.uint8)
    start = 0
    for chunk, span in zip(chunks, spans, strict=True):
        block[start:start + chunk.nbytes] = chunk.view(np.uint8).reshape(-1)
        start += span
    return block, spans, peer_counts


def _offspring_counts(starts, throughput):
    """Keep the draw table, device launch and next population sizes in agreement."""
    if throughput:
        return starts // 4, starts // 16
    mutations = starts // 2
    return mutations, max(mutations // 8, 1)


def _draw_table(rng, starts, center, size, torsions, history, throughput=False):
    """Generate one round, preserving DockingSession._dock_batch draw order by default.

    Each double row is a parent index, translation delta, rotation quaternion
    and torsion deltas. The tail contains fresh float32 states converted to
    double exactly. The device applies the deltas to the selected parents.
    """
    count, fresh = _offspring_counts(starts, throughput)
    table = np.zeros((count + fresh, 8 + torsions), np.float64)
    if throughput:
        radius, angle = _THROUGHPUT_SCALES[len(history) - 1]
        # Parents are ranked best first. Draw six rows in this order for seed reproducibility.
        draws = rng.choice(history[-1], size=(6, count))
        table[:count, 0] = draws.min(axis=0)
    else:
        radius, angle = (1.8, 0.65) if len(history) % 2 else (0.9, 0.36)
        table[:count, 0] = rng.choice(history[-1], size=count)
    table[:count, 1:4] = rng.normal(0, radius, (count, 3))
    axis = rng.normal(size=(count, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    half = rng.normal(0, angle / 2, (count, 1))
    table[:count, 4:7] = axis * np.sin(half)
    table[:count, 7:8] = np.cos(half)
    if torsions:
        change = rng.random((count, torsions)) < 0.36
        table[:count, 8:] = rng.normal(0, 2 * angle, change.shape) * change
    table[count:, 1:] = _random_states(rng, fresh, center, size, torsions)
    return table


def _full_grid(shape, counts, limit, exact, *, chunked=False):
    """The block-cooperative grid kernel requires eight live poses per block."""
    return (not exact and shape in ((32, 8), (48, 12))
            and (max(counts) <= limit or (chunked and limit >= 8 and limit % 8 == 0))
            and all(count % 8 == 0 for count in counts))


class _Lane(DockingSession):
    """An isolated set of mutable state for one in-flight group at a time."""

    def __init__(self, session, context, programs, search, seed, throughput=False):
        # As with fork_queue(), retain the shared map/receptor buffers. Rebind
        # every kernel used here, including the uncertain-distance fallback.
        self.__dict__.update(vars(session))
        self.context = context
        self.queue = self._api.CommandQueue(context)
        self._throughput = throughput
        self._build_options = [*session._build_options, "-DSHOAL_CUDA_PIPELINE"]
        if throughput:
            # NVRTC options are part of the cubin cache key. Keep the packed source prefix
            # intact so the backend still selects its eight-warp stream kernels.
            self._build_options.append("-DSHOAL_THROUGHPUT")
        # Use a private source variant. The session and the largest shape
        # always take the original index lists, including on other streams.
        if self._stream_contacts is not None and (throughput or (search.starts, search.steps) == (512, 60)):
            self._build_options.append(f"-DSHOAL_GRID_STEPS={search.steps}")
            self._source = ("#define SHOAL_PACKED_CONTACTS\n#define SHOAL_CONTACT_WIDTH 4.0f\n"
                            + self._source)
        else:
            self._stream_contacts = None
        self._programs = programs
        self._kernels = {}
        self._grid_kernels = {}
        # The shape-independent pipeline kernels live in a specialized module.
        self._kernels_for(_SHAPES[0])
        self.program = copy(programs[_SHAPES[0]])
        self.program.functions = {}
        self._cluster_kernel = self.program.pose_conflicts
        self.selection = (self.program.rank_resident, self.program.pair_resident,
                          self.program.pick_resident, self.program.gather_resident,
                          self.program.parent_headers)
        self.search = search
        self.seed = seed
        self.slots = {}
        self.graphs = {}
        self.populations = {}
        self.draws = {}
        self.rng_states = {}

    def _buffer(self, size):
        return self._api.Buffer(self.context, 0, size=size)

    def _read_buffer(self, array):
        """Route uploads, including the ranking fallback, through this lane."""
        if not array.size:
            array = np.zeros(1, dtype=array.dtype)
        buf = self._buffer(array.nbytes)
        self.context.upload(buf, array)
        return buf

    def _slot(self, name, size):
        """Keep selection graph addresses stable until their size class grows."""
        if name not in self.slots or self.slots[name].capacity < size:
            self.slots[name] = self._buffer(size)
        return self.slots[name]

    def _upload(self, name, array):
        slot = self._slot(name, array.nbytes)
        self.context.upload(slot, array)
        return slot

    def _geometry_buffers(self, ligands):
        block, spans, peer_counts = _geometry(ligands)
        buf = self._read_buffer(block)
        views = []
        offset = 0
        for span in spans:
            views.append(buf.get_sub_region(offset, span))
            offset += span
        return views, peer_counts

    def _draw(self, torsions, history):
        """Resume the per-ligand RNG after exactly these earlier selections.

        The seed, box and starts are constant for a lane. Parent counts affect
        rng.choice, so torsion count alone is insufficient for later rounds.
        Replay a missing prefix on cache eviction to keep RNGs independent.
        """
        rng = np.random.default_rng(self.seed)
        starts = self.search.starts
        if history:
            previous = torsions, history[:-1]
            if previous not in self.rng_states:
                self._draw(*previous)
            rng.bit_generator.state = self.rng_states[previous]
            data = _draw_table(rng, starts, self.center, self.size, torsions, history,
                               throughput=self._throughput)
        else:
            data = _random_states(rng, starts, self.center, self.size, torsions)
        if len(self.rng_states) >= 128:
            self.rng_states.pop(next(iter(self.rng_states)))
        self.rng_states[torsions, history] = rng.bit_generator.state
        return data

    def _pack_states(self, sources, widths, counts):
        """Concatenate resident initial or finalist states without a host copy."""
        plan = []
        offset = 0
        for source, width, count in zip(sources, widths, counts, strict=True):
            size = width * count
            plan.append((source, offset, size))
            offset += size
        out = self._slot("input", 4 * offset)
        desc = self._read_buffer(np.asarray(plan, np.uint64))
        self.program.compact_inputs(self.queue, (256 * len(plan),), (256,), desc, out)
        return out

    def _starts(self, widths, counts):
        """Cache one initial population per torsion count on this stream."""
        for width in widths:
            if width not in self.populations:
                self.populations[width] = self._read_buffer(self._draw(width - 7, ()))
        sources = [self.populations[width].pointer for width in widths]
        return self._pack_states(sources, widths, counts)

    def _children(self, packet, stride, widths, counts, histories):
        """Build parents, mutated offspring and fresh states in the input slot."""
        mutations, fresh = _offspring_counts(self.search.starts, self._throughput)
        cache_limit, _ = _draw_limits(self.search.starts, self._throughput)
        target = self.search.finalists
        plan = []
        keep_alive = []  # A table evicted during this loop may still be in the plan.
        sizes = []
        offset = 0
        for i, (width, count) in enumerate(zip(widths, counts, strict=True)):
            histories[i] += (count,)
            key = width - 7, histories[i]
            if key not in self.draws:
                if len(self.draws) >= cache_limit:
                    self.draws.pop(next(iter(self.draws)))
                self.draws[key] = self._read_buffer(self._draw(*key))
            table = self.draws[key]
            keep_alive.append(table)
            plan.append((table.pointer, offset, count, width))
            sizes.append(count + mutations + fresh)
            offset += sizes[-1] * width
        desc = self._read_buffer(np.asarray(plan, np.uint64))
        out = self._slot("input", 4 * offset)
        self.program.seed_children(
            self.queue, (target + mutations + fresh, len(widths)), (128, 1), packet, desc, out,
            np.int32(stride), np.int32(target), np.int32(mutations), np.int32(fresh))
        return out, sizes


    def _launch(self, ligands, buffers, peer_counts, initial, counts, rate, *, exact=False):
        """Populate the rigid ten-int descriptor consumed by relax_batch."""
        jobs = []
        atoms = torsions = peers = states = poses = coords = 0
        for i, (ligand, count) in enumerate(zip(ligands, counts, strict=True)):
            n, t = len(ligand.coords), len(ligand.axes)
            jobs.append((n, t, count, states, poses, coords, atoms, torsions, atoms + i, peers))
            atoms += n
            torsions += t
            peers += peer_counts[i]
            states += count * (7 + t)
            poses += count
            coords += count * n
        metadata = self._upload("jobs", np.asarray(jobs, np.int32))
        state = self._slot("states", states * 4)
        scores = self._slot("scores", poses * 8)
        positions = self._slot("positions", coords * 16)
        shape = self._shape_for(max(job[0] for job in jobs), max(job[1] for job in jobs))
        _, relax = self._kernels_for(shape)
        steps = self.search.refine_steps if exact else self.search.steps
        limit = _MAX_POSES // len(jobs)
        longest = max(counts)
        tiles = self._tile_offsets, self._tile_atoms, self._tiles
        if self._stream_contacts is not None and shape != _SHAPES[-1]:
            tiles = self._stream_contacts
            # Launch splits must leave all eight warps active in a grid block.
            # A ligand that ends early leaves only whole blocks inactive.
            if self._throughput:
                limit -= limit % 8
            if _full_grid(shape, counts, limit, exact, chunked=self._throughput):
                # Bind on this lane only. Kernel argument packs are mutable.
                relax = self._grid_kernels.get(shape)
                if relax is None:
                    relax = self._api.Kernel(self._programs[shape], "relax_grid")
                    self._grid_kernels[shape] = relax
        for start in range(0, longest, limit):
            size = min(limit, longest - start)
            relax(self.queue, (size * _WIDTH, len(jobs)), (_WIDTH, 1),
                  initial, state, scores, positions, *buffers, self._maps, self._receptor,
                  tiles[0], tiles[1], self._origin, np.float32(1 / self.spacing),
                  self._dims, tiles[2], np.int32(steps), np.float32(rate), np.int32(exact),
                  np.int32(start), metadata)
        return jobs, metadata, state, scores, positions

    def _layout(self, heavy, rmsd):
        """Build the heavy-atom layout and two float cutoffs used by pair_resident."""
        layout = np.zeros((len(heavy), 131), np.int32)
        for row, mask in zip(layout, heavy, strict=True):
            ids = np.flatnonzero(mask)
            cutoff = np.float32(rmsd * rmsd * len(ids))
            row[0] = len(ids)
            row[1:3].view(np.float32)[:] = cutoff, np.float32(1e-4 * cutoff)
            row[3:3 + len(ids)] = ids
        return self._upload(("heavy", rmsd), layout)

    def _selection_graph(self, n, stride, population, metadata, states, scores, positions,
                         order, atoms, packet, masks, headers):
        """Capture only the selection kernels. No allocations or copies during capture."""
        api = self._api
        driver, check = api.driver, api._checked
        stream = self.context.stream
        # Scalar launch parameters and all pointers are captured by value.
        # Each graph may replay with new descriptors and new ligand contents.
        buffers = metadata, states, scores, positions, order, atoms, packet, masks, headers
        key = n, stride, population, tuple(buf.pointer for buf in buffers)
        if key in self.graphs:
            return self.graphs[key]

        rank, pair, pick, gather, header = self.selection
        if population > 2048:
            # Resolve the lane's kernel handles before entering capture.
            rank_runs = self.program.rank_resident_runs
            merge_runs = self.program.merge_resident_runs
        target = self.search.finalists
        stride32, target32 = np.int32(stride), np.int32(target)
        mode = driver.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
        check(driver.cuStreamBeginCapture(stream, mode))
        try:
            if population <= 2048:
                rank(self.queue, (n * 256,), (256,), scores, metadata, order, packet, stride32)
            else:
                # The merge consumes the last full keys before pair reuses masks.
                runs = (population + 2047) // 2048
                rank_runs(self.queue, (runs * 256, n), (256, 1), scores, metadata,
                          masks, packet, stride32)
                merge_runs(self.queue, (population, n), (256, 1), metadata, masks,
                           order, packet, stride32)
            # The first window handles common cases. Subsequent windows fit
            # the 12-word conflict masks and skip ligands that already finished.
            for start in (0, *range(128, population, 384)):
                width = min(128 if start == 0 else 384, population - start)
                height = (width + target + 3) // 4 * 4
                args = stride32, target32, np.int32(start), np.int32(width)
                pair(self.queue, (width, height, n), (32, 4, 1), positions, metadata,
                     order, atoms, packet, masks, *args)
                pick(self.queue, (n,), (1,), metadata, order, packet, masks, *args)
            gather(self.queue, (128 * n,), (128,), states, metadata, packet, stride32, target32)
            header(self.queue, (n,), (128,), packet, headers, np.int32(n), stride32)
        except BaseException:
            # An invalidated capture must still be ended. Preserve the launch
            # error and discard a partial graph if the driver returned one.
            status, graph = driver.cuStreamEndCapture(stream)
            if not int(status) and graph:
                check(driver.cuGraphDestroy(graph))
            raise
        graph = check(driver.cuStreamEndCapture(stream))
        try:
            if len(self.graphs) >= 128:
                check(driver.cuGraphExecDestroy(self.graphs.pop(next(iter(self.graphs)))))
            self.graphs[key] = check(driver.cuGraphInstantiate(graph, 0))
        finally:
            check(driver.cuGraphDestroy(graph))
        return self.graphs[key]

    def _select_uncertain(self, job, states, scores, positions, heavy, rmsd):
        """Reuse the normal GPU/NumPy predicate for a borderline ligand."""
        atoms, torsions, count, state, pose, coord = job[:6]
        host = np.empty((count, 7 + torsions), np.float32)
        energy = np.empty((count, 2), np.float32)
        self._download(host, states.get_sub_region(state * 4, host.nbytes))
        self._download(energy, scores.get_sub_region(pose * 8, energy.nbytes))
        coords = positions.get_sub_region(coord * 16, count * atoms * 16)
        candidates = _Candidates(host, energy, coords, atoms)
        indices = self._select_on_gpu(candidates, energy.sum(axis=1), heavy,
                                      self.search.finalists, rmsd)
        return host[indices]

    def _survivors(self, batch, heavy, layout, rmsd):
        """Read counts and status, leaving the actual parent states on the GPU."""
        jobs, metadata, states, scores, positions = batch
        n = len(jobs)
        if not all(1 <= job[2] <= 8192 for job in jobs):
            raise ValueError("CUDA selection requires 1-8192 poses per ligand")
        population = (max(job[2] for job in jobs) + 31) // 32 * 32
        target = self.search.finalists
        stride = 2 + target + target * (7 + max(job[1] for job in jobs))
        packet = self._slot("packet", n * stride * 4)
        order = self._slot("order", n * max(2048, population) * 4)
        # One uint2 per conflict word, or one temporary ulong per pose.
        masks = self._slot("masks", n * max((384 + target) * 12, population) * 8)
        headers = self._slot("headers", n * 8)
        graph = self._selection_graph(n, stride, population, metadata, states, scores, positions,
                                      order, layout, packet, masks, headers)
        self._api._checked(self._api.driver.cuGraphLaunch(graph, self.context.stream))
        heads = np.empty((n, 2), np.int32)
        yield from self.context.readback(heads, headers)
        if np.any(heads[:, 1] == 2):
            raise RuntimeError("GPU search produced a non-finite score")
        counts = heads[:, 0].tolist()
        for i in np.flatnonzero(heads[:, 1]):
            if heads[i, 1] != 1:
                raise RuntimeError("Unknown CUDA selection status")
            selected = self._select_uncertain(jobs[i], states, scores, positions, heavy[i], rmsd)
            counts[i] = len(selected)
            self.context.upload(packet, selected, offset=(int(i) * stride + 2 + target) * 4)
        if not all(0 < m <= min(job[2], target) for m, job in zip(counts, jobs, strict=True)):
            raise RuntimeError("Invalid CUDA selection count")
        return packet, stride, counts

    def _top(self, batch, ligands):
        """Download only the first ranked pose per job after exact refinement."""
        jobs, metadata, _, scores, positions = batch
        stride = 3 + 3 * max(job[0] for job in jobs)
        rows = np.empty((len(jobs), stride), np.float32)
        dest = self._slot("top", rows.nbytes)
        self.program.compact_output(self.queue, (128 * len(jobs),), (128,),
                                    scores, positions, metadata, dest, np.int32(stride))
        yield from self.context.readback(rows, dest)
        if np.any(rows[:, 2]):
            raise RuntimeError("GPU refinement produced a non-finite coordinate or score")
        poses = []
        for row, ligand in zip(rows, ligands, strict=True):
            inter, intra = float(row[0]), float(row[1])
            coords = row[3:3 + 3 * len(ligand.coords)].reshape(-1, 3).copy()
            score = self._affinity(ligand, inter, intra, intra)
            poses.append(Pose(coords, score, inter, intra, 0.0, 0.0))
        return poses

    def run(self, group):
        """Suspend once per header transfer and once for the final poses."""
        started = time.perf_counter()
        items = [item[0] for item in group]
        if not all(isinstance(ligand, Ligand) for ligand in items):
            raise ValueError("CUDA stream jobs require prepared rigid ligands")
        order = sorted(range(len(items)), reverse=True,
                       key=lambda i: (len(items[i].coords), len(items[i].axes)))
        ligands = [items[i] for i in order]
        self._shape_for(max(len(ligand.coords) for ligand in ligands),
                        max(len(ligand.axes) for ligand in ligands))
        buffers, peers = self._geometry_buffers(ligands)
        heavy = [self._heavy_atoms(ligand) for ligand in ligands]
        widths = [7 + len(ligand.axes) for ligand in ligands]
        prepared = time.perf_counter()

        histories = [()] * len(ligands)
        counts = [self.search.starts] * len(ligands)
        initial = self._starts(widths, counts)
        layout = self._layout(heavy, 1.6)
        for rate in (0.38, 0.28, 0.22):
            batch = self._launch(ligands, buffers, peers, initial, counts, rate)
            parents, stride, counts = yield from self._survivors(batch, heavy, layout, 1.6)
            initial, counts = self._children(parents, stride, widths, counts, histories)
        batch = self._launch(ligands, buffers, peers, initial, counts, 0.22)
        layout = self._layout(heavy, 1.25)
        packet, stride, counts = yield from self._survivors(batch, heavy, layout, 1.25)
        sources = [packet.pointer + 4 * (stride * i + 2 + self.search.finalists)
                   for i in range(len(ligands))]
        final = self._pack_states(sources, widths, counts)
        explored = time.perf_counter()
        batch = self._launch(ligands, buffers, peers, final, counts, 0.13, exact=True)
        poses = yield from self._top(batch, ligands)
        finished = time.perf_counter()
        # Maps were built once, before dispatching any batch. Wall times
        # include work overlapped with other streams.
        seconds = {"ligands": prepared - started, "maps": 0.0, "search": explored - prepared,
                   "refine": finished - explored, "total": finished - started, "jobs": len(ligands)}
        results = [None] * len(ligands)
        for i, pose in zip(order, poses, strict=True):
            results[i] = self._result(items[i], [pose], dict(seconds))
        return results
