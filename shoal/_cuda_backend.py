"""Experimental CUDA Driver API backend for Shoal's shared docking kernels."""

import ctypes
from hashlib import sha256
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import local
from types import SimpleNamespace

from cuda.bindings import driver, nvrtc


_active = local()


def _checked(result):
    """Return the payload of a CUDA or NVRTC call, or raise its error."""
    status, *values = result
    if int(status):
        raise RuntimeError(f"CUDA: {status.name}")
    if len(values) == 1:
        return values[0]
    return tuple(values)


def devices():
    """List CUDA devices with the limits needed by the docking scheduler."""
    _checked(driver.cuInit(0))
    version = _checked(driver.cuDriverGetVersion())
    driver_version = f"CUDA API {version // 1000}.{version % 1000 // 10}"
    attributes = driver.CUdevice_attribute
    found = []
    for ordinal in range(_checked(driver.cuDeviceGetCount())):
        handle = _checked(driver.cuDeviceGet(ordinal))
        name = _checked(driver.cuDeviceGetName(128, handle)).split(b"\0", 1)[0].decode()
        major, minor = (
            _checked(driver.cuDeviceGetAttribute(attribute, handle)) for attribute in (
                attributes.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                attributes.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            )
        )
        memory = _checked(driver.cuDeviceTotalMem(handle))
        found.append(SimpleNamespace(
            handle=handle, name=name, architecture=f"sm_{major}{minor}", driver_version=driver_version,
            platform=SimpleNamespace(name="CUDA"), vendor_id=0x10DE,
            host_unified_memory=False, global_mem_size=memory, max_mem_alloc_size=memory,
            mem_base_addr_align=128, max_work_group_size=_checked(driver.cuDeviceGetAttribute(
                attributes.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, handle)),
            max_compute_units=_checked(driver.cuDeviceGetAttribute(
                attributes.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, handle)),
        ))
    return found


class Context:
    """Own one stream and recycle device allocations on that stream."""

    def __init__(self, selected):
        self.device, = selected
        self.handle = _checked(driver.cuDevicePrimaryCtxRetain(self.device.handle))
        self.activate()
        self.stream = _checked(driver.cuStreamCreate(0))
        self.allocations = []
        self.modules = []
        self.free = {}
        self.pending_uploads = []

    def activate(self):
        """Bind this session's device on the calling thread."""
        if getattr(_active, "context", None) != self.handle:
            _checked(driver.cuCtxSetCurrent(self.handle))
            _active.context = self.handle

    def allocate(self, nbytes):
        """Borrow a device allocation in the nearest power-of-two size class."""
        self.activate()
        size = 1 << (max(1, int(nbytes)) - 1).bit_length()
        available = self.free.setdefault(size, [])
        if available:
            return available.pop(), size
        address = int(_checked(driver.cuMemAlloc(size)))
        self.allocations.append(address)
        return address, size

    def synchronize(self):
        """Wait for queued work and release completed host upload buffers."""
        self.activate()
        _checked(driver.cuStreamSynchronize(self.stream))
        self.pending_uploads.clear()

    def __del__(self):
        """Release modules and allocations after the last buffer or kernel."""
        if getattr(self, "stream", None) is None:
            return
        try:
            driver.cuCtxSetCurrent(self.handle)
            _active.context = None
            driver.cuStreamSynchronize(self.stream)
            for module in self.modules:
                driver.cuModuleUnload(module)
            for address in self.allocations:
                driver.cuMemFree(address)
            driver.cuStreamDestroy(self.stream)
            driver.cuDevicePrimaryCtxRelease(self.device.handle)
        except (AttributeError, TypeError, RuntimeError):
            # Driver module state may already be gone during process shutdown.
            pass


class CommandQueue:
    """Expose a CUDA stream to the docking scheduler."""

    def __init__(self, context, *, properties=0):
        self.context = context
        self.profile = bool(properties)


class Buffer:
    """A device allocation or a view that keeps its parent alive."""

    def __init__(self, context, flags, size=0, *, hostbuf=None):
        self.context = context
        self.owner = None
        self.flags = flags
        size = hostbuf.nbytes if hostbuf is not None else size
        self.pointer, self.capacity = context.allocate(size)
        if hostbuf is not None:
            _checked(driver.cuMemcpyAsync(self.pointer, hostbuf.ctypes.data, size, context.stream))
            context.pending_uploads.append(hostbuf)

    def get_sub_region(self, origin, size):
        """Return a view at a byte offset into the allocation."""
        if origin < 0 or size <= 0 or origin + size > self.capacity:
            raise ValueError("Invalid CUDA buffer view")
        view = object.__new__(type(self))
        view.context = self.context
        view.owner = self
        view.flags = self.flags
        view.pointer = self.pointer + int(origin)
        view.capacity = size
        return view

    def __del__(self):
        """Allow the next operation on the stream to reuse the buffer."""
        if getattr(self, "owner", None) is None and hasattr(self, "pointer"):
            self.context.free[self.capacity].append(self.pointer)


class _Event:
    """Provide optional GPU timestamps around an operation on a stream."""

    def __init__(self, queue):
        self.context = queue.context
        self.start = self.end = None
        if queue.profile:
            self.start = _checked(driver.cuEventCreate(0))
            self.end = _checked(driver.cuEventCreate(0))
            _checked(driver.cuEventRecord(self.start, self.context.stream))

    def record_end(self):
        """Record the end timestamp after the caller enqueues the operation."""
        if self.end is not None:
            _checked(driver.cuEventRecord(self.end, self.context.stream))

    def wait(self):
        """Finish the stream before exposing results to the CPU."""
        self.context.synchronize()

    @property
    def profile(self):
        """Expose elapsed device time in the scheduler's nanosecond units."""
        milliseconds = _checked(driver.cuEventElapsedTime(self.start, self.end))
        return SimpleNamespace(start=0, end=milliseconds * 1e6)

    def __del__(self):
        """Release CUDA timestamp events."""
        for event in (getattr(self, "start", None), getattr(self, "end", None)):
            if event is not None:
                driver.cuEventDestroy(event)


def enqueue_copy(queue, destination, source, *, dst_offset=0):
    """Copy between NumPy and device memory, waiting for host readback."""
    context = queue.context
    context.activate()
    event = _Event(queue)
    if isinstance(destination, Buffer):
        _checked(driver.cuMemcpyAsync(destination.pointer + int(dst_offset), source.ctypes.data,
                                      source.nbytes, context.stream))
        context.pending_uploads.append(source)
        event.record_end()
    else:
        _checked(driver.cuMemcpyAsync(destination.ctypes.data, source.pointer,
                                      destination.nbytes, context.stream))
        event.record_end()
        event.wait()
    return event


def _pack_pose_warps(source, warps):
    """Give each warp in a CUDA block its own pose index and shared scratch."""
    start = source.index('extern "C" __global__ __launch_bounds__(WIDTH * 1 * 1) void relax(')
    kernels = source[start:].replace(
        "__launch_bounds__(WIDTH * 1 * 1)", f"__launch_bounds__(WIDTH * {warps})",
    )
    kernels = kernels.replace(
        "\n) {\n    int lane = get_local_id(0), pose = get_group_id(0) + pose_offset;",
        f"""
    , int launch_poses
) {{
    int warp = threadIdx.y;
    int index = blockIdx.x * {warps} + warp;
    if (index >= launch_poses) return;
    int lane = threadIdx.x, pose = index + pose_offset;""",
    )
    kernels = kernels.replace(
        """    __shared__ float p[7 + MAX_TORSIONS], best[7 + MAX_TORSIONS];
    __shared__ float update[MAX_PARAMETERS];
    __shared__ float2 trig[MAX_TORSIONS];
    __shared__ float4 positions[MAX_ATOMS], gradients[MAX_ATOMS];
#ifndef SHOAL_WARP_REDUCE
    __shared__ float2 partial[WIDTH];
    __shared__ int improved;
#endif""",
        f"""    __shared__ float pose_state[{warps}][2 * (7 + MAX_TORSIONS) + MAX_PARAMETERS];
    float *p = pose_state[warp], *best = p + 7 + MAX_TORSIONS;
    float *update = best + 7 + MAX_TORSIONS;
    __shared__ float2 pose_trig[{warps}][MAX_TORSIONS];
    float2 *trig = pose_trig[warp];
    __shared__ float4 pose_coords[{warps}][MAX_ATOMS], pose_grads[{warps}][MAX_ATOMS];
    float4 *positions = pose_coords[warp], *gradients = pose_grads[warp];
#ifndef SHOAL_WARP_REDUCE
    __shared__ float2 pose_partial[{warps}][WIDTH];
    __shared__ int pose_improved[{warps}];
    float2 *partial = pose_partial[warp];
    int &improved = pose_improved[warp];
#endif""",
    )
    if kernels.count("int launch_poses") != 2 or kernels.count("float *p = pose_state[warp]") != 2:
        raise RuntimeError("Could not specialize both CUDA relaxation kernels")
    return source[:start] + kernels


def _cuda_source(source, warps):
    """Translate the limited OpenCL dialect in docking.cl to CUDA C++."""
    source = re.sub(r"\((float[2348]|int[234]|uint2)\)\(", r"\1(", source)
    source = re.sub(r"\.xyz\b", ".xyz()", source)
    source = re.sub(r"(\w+)\.xyz\(\) = ([^;]+);", r"\1.set_xyz(\2);", source)
    source = re.sub(r"(\w+)\.xyz\(\) \+= ([^;]+);", r"\1.add_xyz(\2);", source)
    source = re.sub(r"\b(global|local(?= const))\s+", "", source)
    source = re.sub(r"(?m)^[ \t]*local(?= )", "    __shared__", source)
    source = re.sub(r"(?m)^constant ", "__constant__ ", source)
    source = re.sub(r"(?m)^(inline|static) ", "DEVICE ", source)
    source = re.sub(
        r"__attribute__\(\(reqd_work_group_size\(([^,]+), ([^,]+), ([^)]+)\)\)\)\s*kernel",
        r'extern "C" __global__ __launch_bounds__(\1 * \2 * \3)', source,
    )
    source = source.replace("kernel void", 'extern "C" __global__ void')
    source = source.replace("barrier(CLK_LOCAL_MEM_FENCE);", "__syncthreads();")
    # Each relax workgroup is exactly one warp, so warp barriers order its shared state.
    relax = source.index("void relax(")
    source = source[:relax] + source[relax:].replace("__syncthreads();", "__syncwarp();")
    # Produce the same masks directly from the four warps in a comparison tile.
    start = source.index("    __shared__ uint tags[128];")
    end = source.index("\n}", start)
    source = source[:start] + """    uint2 masks(__ballot_sync(0xffffffffu, flag == 1u),
                __ballot_sync(0xffffffffu, flag == 2u));
    if (lane == 0 && pivot < previous + rows)
        conflicts[pivot * words + get_group_id(0)] = masks;""" + source[end:]
    source = source.replace("int lane = get_local_id(0), slot = get_local_id(1) * 32;",
                            "int lane = get_local_id(0);")
    start = source.index("        uint other;")
    end = source.index("\n    }", start)
    source = source[:start] + "        value += __shfl_xor_sync(0xffffffffu, value, offset);" + source[end:]
    if warps > 1:
        source = _pack_pose_warps(source, warps)
    header = Path(__file__).with_name("cuda_vectors.cuh").read_text(encoding="utf-8")
    return header + "\n" + source


def _compile(source, options):
    """Compile a CUDA binary for the selected SM and cache it across processes."""
    version = _checked(nvrtc.nvrtcVersion())
    key = sha256(repr((options, version)).encode() + source.encode()).hexdigest()
    root = Path(os.environ.get("SHOAL_CUDA_CACHE", Path.home() / ".cache" / "shoal" / "cuda"))
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{key}.cubin"
    if path.is_file():
        return path.read_bytes()
    program = _checked(nvrtc.nvrtcCreateProgram(source.encode(), b"shoal.cu", 0, [], []))
    try:
        status, = nvrtc.nvrtcCompileProgram(program, len(options), options)
        if int(status):
            log = bytearray(_checked(nvrtc.nvrtcGetProgramLogSize(program)))
            _checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError("CUDA kernel compilation failed:\n" + log.decode().rstrip("\0"))
        cubin = bytearray(_checked(nvrtc.nvrtcGetCUBINSize(program)))
        _checked(nvrtc.nvrtcGetCUBIN(program, cubin))
    finally:
        _checked(nvrtc.nvrtcDestroyProgram(program))
    # A complete binary is published atomically even if workers compile at once.
    with NamedTemporaryFile(dir=root, suffix=".cubin.tmp", delete=False) as pending:
        pending.write(cubin)
    Path(pending.name).replace(path)
    return cubin


class Program:
    """Load one CUDA module for a scoring mode and ligand shape."""

    def __init__(self, context, source):
        self.context = context
        self.source = source
        self.functions = {}
        self.warps = int(os.environ.get("SHOAL_CUDA_POSES_PER_BLOCK", "2"))
        if self.warps not in (1, 2, 4, 8):
            raise ValueError("SHOAL_CUDA_POSES_PER_BLOCK must be 1, 2, 4, or 8")

    def build(self, *, options):
        """Compile or load the SM-specific device binary."""
        flags = [f"--gpu-architecture={self.context.device.architecture}".encode(), b"--std=c++14"]
        flags.extend(option.encode() for option in options if option.startswith("-D"))
        cubin = _compile(_cuda_source(self.source, self.warps), flags)
        self.context.activate()
        self.module = _checked(driver.cuModuleLoadData(cubin))
        self.context.modules.append(self.module)
        return self

    def __getattr__(self, name):
        """Bind and cache a named kernel."""
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in self.functions:
            self.functions[name] = Kernel(self, name)
        return self.functions[name]


class Kernel:
    """Pack Shoal's scalar, vector and buffer arguments for CUDA launch."""

    def __init__(self, program, name):
        self.function = _checked(driver.cuModuleGetFunction(program.module, name.encode()))
        self.warps = program.warps if name in ("relax", "relax_batch") else 1
        self.arguments = None

    def __call__(self, queue, global_size, local_size, *args):
        """Translate work-item counts into a CUDA launch grid."""
        block = tuple(local_size or (128,))
        block += (1,) * (3 - len(block))
        dims = tuple(global_size) + (1,) * (3 - len(global_size))
        grid = tuple((size + size_per_block - 1) // size_per_block
                     for size, size_per_block in zip(dims, block, strict=True))
        if self.warps > 1:
            poses, jobs, depth = grid
            block = (32, self.warps, 1)
            grid = ((poses + self.warps - 1) // self.warps, jobs, depth)
        if self.arguments is None:
            count = len(args) + (self.warps > 1)
            self.arguments = (ctypes.c_uint64 * (2 * count))()
            base = ctypes.addressof(self.arguments)
            self.addresses = (ctypes.c_void_p * count)(
                *(base + 16 * i for i in range(count)))
        for i, arg in enumerate(args):
            if isinstance(arg, Buffer):
                self.arguments[2 * i] = arg.pointer
            elif arg is None:
                self.arguments[2 * i] = 0
            else:
                raw = arg.tobytes()
                ctypes.memmove(self.addresses[i], raw, len(raw))
        if self.warps > 1:
            self.arguments[2 * len(args)] = poses
        queue.context.activate()
        event = _Event(queue)
        _checked(driver.cuLaunchKernel(
            self.function, *grid, *block, 0, queue.context.stream,
            ctypes.addressof(self.addresses), 0,
        ))
        event.record_end()
        return event

    def get_work_group_info(self, attribute, device):
        """Return static shared memory reserved per CUDA block."""
        return _checked(driver.cuFuncGetAttribute(
            driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, self.function))
