"""Share an immutable GPU map allocation across Windows OpenCL processes."""
from contextlib import contextmanager
import ctypes as c
from ctypes import wintypes as w
import sys
from typing import NamedTuple

import pyopencl as cl


_CUDA_ALLOC_PINNED = 1
_CUDA_LOCATION_DEVICE = 1
_CUDA_HANDLE_WIN32 = 2
_CUDA_ATTR_WIN32_HANDLE_SUPPORTED = 104
_CL_HANDLE_OPAQUE_WIN32 = 0x2061
_CL_DEVICE_PCI_BUS_INFO = 0x410F


class SharedMapsUnavailable(RuntimeError):
    """The device or driver cannot provide a shared map allocation."""

def supports_sharing(device):
    """Check the platform and OpenCL capabilities required by the tested backend."""
    required = {"cl_khr_external_memory", "cl_khr_external_memory_win32", "cl_khr_pci_bus_info"}
    return sys.platform == "win32" and device.vendor_id == 0x10DE and required <= set(device.extensions.split())


class SharedMaps(NamedTuple):
    """The parent's handle and map layout passed to each spawned worker."""

    owner_pid: int
    handle: int
    size: int
    capacity: int
    atom_types: frozenset[int]


class _ObjectAttributes(c.Structure):
    _fields_ = [("length", w.ULONG), ("root", w.HANDLE), ("name", c.c_void_p),
                ("attributes", w.ULONG), ("descriptor", c.c_void_p), ("qos", c.c_void_p)]


class _Location(c.Structure):
    _fields_ = [("type", c.c_int), ("id", c.c_int)]


class _Allocation(c.Structure):
    _fields_ = [("type", c.c_int), ("handles", c.c_int), ("location", _Location),
                ("metadata", c.c_void_p), ("flags", c.c_ubyte * 8)]


class _PCIBusInfo(c.Structure):
    _fields_ = [(field, c.c_uint) for field in ("domain", "bus", "device", "function")]


def _api(lib, name, result, *arguments):
    """Bind a driver function with explicit pointer and integer widths."""
    fn = getattr(lib, name)
    fn.restype = result
    fn.argtypes = arguments
    return fn


def _check(error, call):
    """Turn a CUDA or OpenCL status code into a named exception."""
    if error:
        raise SharedMapsUnavailable(f"{call} returned {error}")


@contextmanager
def allocate_handle(opencl_device, bytes_needed):
    """Allocate device memory on the selected GPU and export a Windows NT handle."""
    if not supports_sharing(opencl_device):
        raise SharedMapsUnavailable("Shared receptor maps require Windows and an NVIDIA GPU with OpenCL external-memory support")
    cuda = c.WinDLL("nvcuda.dll")
    _check(_api(cuda, "cuInit", c.c_int, c.c_uint)(0), "cuInit")
    version = c.c_int()
    _check(_api(cuda, "cuDriverGetVersion", c.c_int, c.POINTER(c.c_int))(c.byref(version)),
           "cuDriverGetVersion")
    if version.value < 12080:
        raise SharedMapsUnavailable("--share-receptor-maps requires a CUDA 12.8 or newer driver interface")
    # OpenCL and CUDA can enumerate the same physical GPU at different indices.
    opencl = c.WinDLL("OpenCL.dll")
    info = _PCIBusInfo()
    get_info = _api(opencl, "clGetDeviceInfo", c.c_int, c.c_void_p, c.c_uint,
                    c.c_size_t, c.c_void_p, c.POINTER(c.c_size_t))
    _check(get_info(opencl_device.int_ptr, _CL_DEVICE_PCI_BUS_INFO, c.sizeof(info),
                    c.byref(info), None), "clGetDeviceInfo(CL_DEVICE_PCI_BUS_INFO_KHR)")
    pci = f"{info.domain:04x}:{info.bus:02x}:{info.device:02x}.{info.function:x}"
    device = c.c_int()
    get_device = _api(cuda, "cuDeviceGetByPCIBusId", c.c_int, c.POINTER(c.c_int), c.c_char_p)
    _check(get_device(c.byref(device), pci.encode("ascii")), "cuDeviceGetByPCIBusId")
    supported = c.c_int()
    get_attribute = _api(cuda, "cuDeviceGetAttribute", c.c_int, c.POINTER(c.c_int),
                         c.c_int, c.c_int)
    _check(get_attribute(c.byref(supported), _CUDA_ATTR_WIN32_HANDLE_SUPPORTED, device.value),
           "cuDeviceGetAttribute")
    if not supported.value:
        raise SharedMapsUnavailable("CUDA device cannot export a Windows NT memory handle")

    security = _ObjectAttributes(c.sizeof(_ObjectAttributes), None, None, 0, None, None)
    prop = _Allocation(_CUDA_ALLOC_PINNED, _CUDA_HANDLE_WIN32,
                       _Location(_CUDA_LOCATION_DEVICE, device.value),
                       c.cast(c.pointer(security), c.c_void_p))
    alignment = c.c_size_t()
    granularity = _api(cuda, "cuMemGetAllocationGranularity", c.c_int, c.POINTER(c.c_size_t),
                       c.POINTER(_Allocation), c.c_uint)
    _check(granularity(c.byref(alignment), c.byref(prop), 0), "cuMemGetAllocationGranularity")
    size = (bytes_needed + alignment.value - 1) // alignment.value * alignment.value

    allocation = c.c_uint64()
    create = _api(cuda, "cuMemCreate", c.c_int, c.POINTER(c.c_uint64), c.c_size_t,
                  c.POINTER(_Allocation), c.c_uint64)
    release = _api(cuda, "cuMemRelease", c.c_int, c.c_uint64)
    export = _api(cuda, "cuMemExportToShareableHandle", c.c_int, c.POINTER(w.HANDLE),
                  c.c_uint64, c.c_uint, c.c_uint64)
    _check(create(c.byref(allocation), size, c.byref(prop), 0), "cuMemCreate")
    handle = w.HANDLE()
    try:
        _check(export(c.byref(handle), allocation, _CUDA_HANDLE_WIN32, 0),
               "cuMemExportToShareableHandle")
    finally:
        _check(release(allocation), "cuMemRelease")
    try:
        yield handle.value, size
    finally:
        close = _api(c.WinDLL("kernel32.dll", use_last_error=True), "CloseHandle", w.BOOL, w.HANDLE)
        if not close(handle):
            raise c.WinError(c.get_last_error())


@contextmanager
def duplicate_handle(owner_pid, handle):
    """Borrow a private handle from the parent for the duration of the worker."""
    import _winapi
    from multiprocessing.reduction import duplicate

    parent = _winapi.OpenProcess(_winapi.PROCESS_DUP_HANDLE, False, owner_pid)
    try:
        own_handle = duplicate(handle, source_process=parent)
    finally:
        _winapi.CloseHandle(parent)
    try:
        yield own_handle
    finally:
        _winapi.CloseHandle(own_handle)


@contextmanager
def imported_buffer(context, queue, handle, size, *, read_only):
    """Import and acquire the exported allocation in a local OpenCL context."""
    opencl = c.WinDLL("OpenCL.dll")
    pointer = c.c_void_p
    property_type = c.c_uint64
    properties = (property_type * 3)(_CL_HANDLE_OPAQUE_WIN32, handle, 0)
    create = _api(opencl, "clCreateBufferWithProperties", pointer, pointer,
                  c.POINTER(property_type), c.c_uint64, c.c_size_t, pointer, c.POINTER(c.c_int))
    error = c.c_int()
    flags = cl.mem_flags.READ_ONLY if read_only else cl.mem_flags.READ_WRITE
    memory = create(context.int_ptr, properties, flags, size, None, c.byref(error))
    _check(error.value, "clCreateBufferWithProperties")
    buffer = cl.Buffer.from_int_ptr(memory, retain=False)

    lookup = _api(opencl, "clGetExtensionFunctionAddressForPlatform", pointer, pointer, c.c_char_p)
    fn_type = c.WINFUNCTYPE(c.c_int, pointer, c.c_uint, c.POINTER(pointer),
                          c.c_uint, c.POINTER(pointer), c.POINTER(pointer))
    buffers = (pointer * 1)(buffer.int_ptr)
    platform = queue.device.platform.int_ptr

    def enqueue(operation):
        """Complete the ownership transition before the next API uses the allocation."""
        address = lookup(platform, operation.encode("ascii"))
        if not address:
            raise SharedMapsUnavailable(f"{operation} is unavailable")
        _check(fn_type(address)(queue.int_ptr, 1, buffers, 0, None, None), operation)
        queue.finish()

    try:
        enqueue("clEnqueueAcquireExternalMemObjectsKHR")
        try:
            yield buffer
        finally:
            enqueue("clEnqueueReleaseExternalMemObjectsKHR")
    finally:
        buffer.release()
