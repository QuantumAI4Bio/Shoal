"""Bundle the CLI for the OS and architecture running this script.

Install this project and PyInstaller in the build environment first. The target
machine needs a compatible GPU driver. The bundle ships kernel sources for runtime
compilation. Windows and Linux users can install the optional CUDA runtime
with the bundled executable.

Build on each target OS and architecture. On macOS, build in a conda-forge
environment with ocl_icd_wrapper_apple to bundle the Apple OpenCL bridge.
"""

import argparse
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = {"Windows": "windows", "Linux": "linux", "Darwin": "macos"}
APPLE_BRIDGE = "libocl_icd_wrapper_apple.dylib"


def main():
    """Build the current platform's executable and optionally archive its directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "native")
    parser.add_argument("--archive", action="store_true", help="also create a zip or tar.gz release archive")
    args = parser.parse_args()
    system = SYSTEMS.get(platform.system())
    if system is None:
        parser.error(f"Unsupported build OS {platform.system()}")
    try:
        from PyInstaller.__main__ import run
        from PyInstaller.utils.hooks import collect_delvewheel_libs_directory
    except ImportError:
        parser.error("Install PyInstaller into this project's build environment first.")

    machine = platform.machine().lower()
    architecture = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    target = args.output_root.resolve() / f"{system}-{architecture}"
    target.mkdir(parents=True, exist_ok=True)
    entry = ROOT / "scripts" / "shoal_launcher.py"
    wheel_data, wheel_libraries = collect_delvewheel_libs_directory("pyopencl")
    apple_bridge = Path(sys.prefix) / "lib" / APPLE_BRIDGE
    if system == "macos" and not apple_bridge.is_file():
        parser.error("Build in a conda-forge environment with ocl_icd_wrapper_apple installed.")

    # Keep the generated spec and intermediate files out of the release bundle.
    with tempfile.TemporaryDirectory(prefix=".build-", dir=target) as build:
        options = [
            "--onedir", "--noconfirm", "--name", "shoal", "--paths", str(ROOT),
            "--distpath", str(target), "--workpath", str(Path(build) / "work"),
            "--specpath", build, "--add-data", f"{ROOT / 'shoal' / 'docking.cl'}:shoal",
            "--add-data", f"{ROOT / 'shoal' / 'cuda_vectors.cuh'}:shoal",
            "--collect-all", "pyopencl", "--exclude-module", "cuda",
        ]
        # Windows OpenCL wheels use a sibling directory for their DLLs. Preserve
        # that layout so PyOpenCL can discover the DLLs when imported.
        for flag, files in (("--add-data", wheel_data), ("--add-binary", wheel_libraries)):
            for source, destination in files:
                options.extend((flag, f"{source}:{destination}"))
        if system == "linux":
            # The optional CUDA packages load ctypes.util from the external runtime.
            options.extend(("--hidden-import", "ctypes.util"))
        if system == "macos":
            options.extend(("--add-binary", f"{apple_bridge}:."))
        run([*options, str(entry)])

    bundle = target / "shoal"
    executable = "shoal.exe" if system == "windows" else "shoal"
    for name in ("README.md", "LICENSE"):
        shutil.copyfile(ROOT / name, bundle / name)
    shutil.copytree(ROOT / "examples", bundle / "examples",
                    ignore=shutil.ignore_patterns("__pycache__", "*_docked.pdbqt", "*_out.pdbqt"))
    if system == "macos":
        shutil.copyfile(ROOT / "licenses" / "ocl_icd_wrapper_apple.txt",
                        bundle / "LICENSE-Apple-OpenCL-bridge.txt")
    subprocess.run([str(bundle / executable), "--help"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([str(bundle / executable), "--version"], check=True)
    print(bundle / executable)
    if args.archive:
        path = target.parent / f"shoal-{system}-{architecture}"
        print(shutil.make_archive(str(path), "zip" if system == "windows" else "gztar",
                                  root_dir=target, base_dir=bundle.name))


if __name__ == "__main__":
    main()
