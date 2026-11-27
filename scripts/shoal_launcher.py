"""Executable entry point that preserves imports from the shoal package."""

from multiprocessing import freeze_support
import os
from pathlib import Path
import sys


if __name__ == "__main__":
    freeze_support()
    if sys.platform == "darwin" and getattr(sys, "frozen", False):
        # Make the relocated bridge visible to PyOpenCL's ICD loader.
        bridge = Path(sys._MEIPASS) / "libocl_icd_wrapper_apple.dylib"
        os.environ.setdefault("OCL_ICD_FILENAMES", str(bridge))
    from shoal.cli import main

    raise SystemExit(main())
