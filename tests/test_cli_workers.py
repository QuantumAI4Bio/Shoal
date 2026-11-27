"""Regression tests for CLI worker sharding, docked poses, and partial failures."""

from pathlib import Path
import subprocess
import sys

import pytest

from shoal.cli import _worker_shards
from shoal.engine import devices


def test_disjoint_worker_shards_keep_full_batches_together():
    """Check that sharding preserves all jobs, keeps full batches, and appends the tail."""
    jobs = list(range(121))
    shards = _worker_shards(jobs, workers=7, batch=16)
    assert [len(shard) for shard in shards] == [16, 16, 16, 16, 16, 16, 25]
    assert [job for shard in shards for job in shard] == jobs
    assert _worker_shards(jobs[:31], workers=7, batch=16) == [jobs[:31]]


def test_cli_workers_preserve_poses_and_report_invalid_inputs(tmp_path):
    """Check serial and concurrent outputs and preserve valid jobs when one ligand fails."""
    try:
        available = devices()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    if not available:
        pytest.skip("No OpenCL GPU")
    example = Path(__file__).resolve().parents[1] / "examples" / "1iep"
    source = (example / "ligand.pdbqt").read_bytes()
    library = tmp_path / "ligands"
    library.mkdir()
    for index in range(9):
        (library / f"{index}.pdbqt").write_bytes(source)
    command = [
        sys.executable, "-m", "shoal", "--receptor", str(example / "receptor.pdbqt"),
        "--config", str(example / "box.txt"), "--ligand-dir", str(library),
        "--batch", "4", "--starts", "32", "--steps", "8", "--rounds", "1",
        "--finalists", "8", "--refine-steps", "4", "--num-modes", "1",
    ]
    for name, settings in (("serial", ["--workers", "1"]), ("parallel", [])):
        result = subprocess.run([*command, "--out-dir", str(tmp_path / name), *settings],
                                capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"with {1 if settings else 2} worker(s)" in result.stdout
    for name in (f"{index}_out.pdbqt" for index in range(9)):
        assert (tmp_path / "serial" / name).read_bytes() == (tmp_path / "parallel" / name).read_bytes()

    invalid = library / "bad.pdbqt"
    invalid.write_text("invalid ligand\n", encoding="utf-8")
    result = subprocess.run([*command, "--out-dir", str(tmp_path / "partial")],
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 1
    assert str(invalid) in result.stderr
    assert len(list((tmp_path / "partial").glob("*_out.pdbqt"))) == 9
