"""Install the NVIDIA runtime beside an opt-in native Shoal executable."""

import os
from pathlib import Path
import platform
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


# The release workflow freezes CPython 3.12 x86-64. Preserve the official
# wheel layout so the CUDA bindings can find their loader and NVRTC libraries.
PYPI = "https://files.pythonhosted.org/packages/"
PATHFINDER = (
    "62/8e/e6101ff068e7e78b362879ffc0c7cbfe68c9742943c9b034f009fe19f88f/"
    "cuda_pathfinder-1.9.1-py3-none-any.whl",
    "b743c132f90ad2d1e71d43fd28f31ebcde518f943e50fd44aca62b2a80d5230d",
)
WHEELS = {
    "win32": (
        (
            "a4/35/71b818233e1ea503face2a0e6f6f2c73ca02b946ca9613104667ba4a8454/"
            "cuda_bindings-12.9.6-cp312-cp312-win_amd64.whl",
            "407b85671c363a5ddf77cd4bdeb05355340a88ac2cd0c6adc1a0f4b4d11c13c2",
        ),
        (
            "52/de/823919be3b9d0ccbf1f784035423c5f18f4267fb0123558d58b813c6ec86/"
            "nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-win_amd64.whl",
            "72972ebdcf504d69462d3bcd67e7b81edd25d0fb85a2c46d3ea3517666636349",
        ),
    ),
    "linux": (
        (
            "3b/69/4b0375e1b120dfa7427c31c8420cfdee596ecd03955fd291a96116fa375d/"
            "cuda_bindings-12.9.6-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "b2b54b95a47104eff56b5155818ab5790e3ccdba8dd51e2928ae56782aaf5b02",
        ),
        (
            "b8/85/e4af82cc9202023862090bfca4ea827d533329e925c758f0cde964cb54b7/"
            "nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
            "210cf05005a447e29214e9ce50851e83fc5f4358df8b453155d5e1918094dcb4",
        ),
    ),
}


def _unpack(wheel, checksum, archive, destination):
    """Download and verify a pinned wheel before extracting its components."""
    from hashlib import file_digest

    print(f"Downloading {wheel.rsplit('/', 1)[-1]}", flush=True)
    with urlopen(PYPI + wheel, timeout=60) as response, archive.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    with archive.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != checksum:
            raise RuntimeError(f"Checksum mismatch for {wheel.rsplit('/', 1)[-1]}")
    with ZipFile(archive) as bundle:
        bundle.extractall(destination)


def activate(destination):
    """Expose the installed wheels and compiler only to the bundled process."""
    if str(destination) not in sys.path:
        sys.path.append(str(destination))
    # CUDA's wheel discovery only examines site-packages. The external runtime
    # uses the same bin/lib layout as the corresponding toolkit component.
    os.environ["CUDA_PATH"] = str(destination / "nvidia" / "cuda_nvrtc")


def install(destination):
    """Install the runtime once and verify the CUDA compiler can load without a GPU."""
    if (sys.platform not in WHEELS or platform.machine().lower() not in ("amd64", "x86_64")
            or sys.version_info[:2] != (3, 12)):
        raise RuntimeError("CUDA setup requires a Windows or Linux x86-64 Shoal bundle built with Python 3.12")
    if not destination.exists():
        with TemporaryDirectory(prefix=".cuda-setup-", dir=destination.parent) as work:
            work = Path(work)
            staging = work / "runtime"
            staging.mkdir()
            for wheel, checksum in (*WHEELS[sys.platform], PATHFINDER):
                _unpack(wheel, checksum, work / "package.whl", staging)
            staging.rename(destination)

    activate(destination)
    from cuda.bindings import nvrtc

    status, major, minor = nvrtc.nvrtcVersion()
    if status != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f"Could not load the CUDA runtime compiler: {status.name}")
    print(f"CUDA runtime ready in {destination} (NVRTC {major}.{minor})")
