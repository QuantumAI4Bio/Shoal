"""Regression tests for CLI validation, concurrent docking, and score reports."""

import csv
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from shoal import cli
from shoal.cli import _worker_shards
from shoal.engine import devices
from shoal.output import open_output


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "1iep"


def _scores(path):
    """Read the UTF-8 library report in output order."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_device_discovery_errors_when_no_gpu_is_available(monkeypatch, capsys):
    """Distinguish an empty GPU list from successful discovery."""
    monkeypatch.setattr(cli, "devices", list)
    assert cli.main(["--list-devices"]) == 1
    assert "No OpenCL GPU found" in capsys.readouterr().err


def test_validate_every_supplied_input_and_existing_output(tmp_path, capsys):
    """Reject silent omissions and overwrites before opening a GPU session."""
    existing = tmp_path / "pose.pdbqt"
    existing.write_text("previous result", encoding="utf-8")
    args = [
        "--receptor", str(EXAMPLE / "receptor.pdbqt"), "--config", str(EXAMPLE / "box.txt"),
        "--ligand", str(EXAMPLE / "ligand.pdbqt"), "--out", str(existing),
    ]
    assert cli.main([*args, "--ligand-dir", str(tmp_path / "typo")]) == 1
    assert "Ligand directory does not exist" in capsys.readouterr().err
    assert cli.main(args) == 1
    assert "Output already exists" in capsys.readouterr().err
    assert existing.read_text(encoding="utf-8") == "previous result"


def test_safe_output_preserves_previous_file_on_failure(tmp_path):
    """Protect prior results and remove incomplete new writes."""
    existing = tmp_path / "existing.txt"
    existing.write_text("previous result", encoding="utf-8")
    with pytest.raises(FileExistsError):
        with open_output(existing, overwrite=False):
            pytest.fail("Opened an existing output without overwrite permission")
    for path, overwrite in ((existing, True), (tmp_path / "new.txt", False)):
        with pytest.raises(RuntimeError, match="interrupted"):
            with open_output(path, overwrite=overwrite) as stream:
                stream.write("incomplete")
                raise RuntimeError("interrupted")
    assert existing.read_text(encoding="utf-8") == "previous result"
    assert set(tmp_path.iterdir()) == {existing}


def test_disjoint_worker_shards_keep_full_batches_together():
    """Check that sharding preserves all jobs, keeps full batches, and appends the tail."""
    jobs = list(range(121))
    shards = _worker_shards(jobs, workers=7, batch=16)
    assert [len(shard) for shard in shards] == [16, 16, 16, 16, 16, 16, 25]
    assert [job for shard in shards for job in shard] == jobs
    assert _worker_shards(jobs[:31], workers=7, batch=16) == [jobs[:31]]


def test_automatic_maps_use_private_buffers_on_macos(monkeypatch):
    """Keep macOS on the ordinary OpenCL path without probing CUDA."""
    with monkeypatch.context() as patch:
        patch.setattr(cli.sys, "platform", "darwin")
        patch.setattr(cli, "_device", lambda _: pytest.fail("Unexpected GPU probe"))
        args = cli._parser().parse_args([])
        with cli._worker_shared_maps(args, None, None) as maps:
            assert maps is None


def test_cuda_workers_use_private_maps(monkeypatch, capsys):
    """Do not probe OpenCL map sharing for a CUDA worker."""
    monkeypatch.setattr(cli, "_device", lambda _: pytest.fail("Unexpected OpenCL GPU probe"))
    args = cli._parser().parse_args(["--backend", "cuda"])
    with cli._worker_shared_maps(args, None, None) as maps:
        assert maps is None
    assert cli.main(["--backend", "cuda", "--share-receptor-maps"]) == 1
    assert "--share-receptor-maps requires --backend opencl" in capsys.readouterr().err


def test_linux_automatic_maps_require_descriptor_support(monkeypatch):
    """Use shared maps automatically only when the driver supports Linux FD imports."""
    device = SimpleNamespace(vendor_id=0x10DE, extensions="cl_khr_external_memory cl_khr_pci_bus_info")
    exported = object()
    monkeypatch.setattr(cli, "_device", lambda _: device)
    monkeypatch.setattr(cli, "_prepare_shared_maps", lambda *_: nullcontext(exported))
    args = cli._parser().parse_args([])
    with monkeypatch.context() as patch:
        patch.setattr(cli.sys, "platform", "linux")
        with cli._worker_shared_maps(args, None, None) as maps:
            assert maps is None
        device.extensions += " cl_khr_external_memory_opaque_fd"
        with cli._worker_shared_maps(args, None, None) as maps:
            assert maps is exported


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_automatic_maps_fall_back_on_export_failure(monkeypatch, capsys, platform):
    """Use private maps on driver failure and surface it when sharing is required."""
    from shoal import _shared_maps

    monkeypatch.setattr(cli, "_device", lambda _: SimpleNamespace())
    monkeypatch.setattr(_shared_maps, "supports_sharing", lambda _: True)

    def fail(*_):
        """Simulate an unsupported allocation before any worker starts."""
        raise _shared_maps.SharedMapsUnavailable("export failed")

    monkeypatch.setattr(cli, "_prepare_shared_maps", fail)
    with monkeypatch.context() as patch:
        patch.setattr(cli.sys, "platform", platform)
        with cli._worker_shared_maps(cli._parser().parse_args([]), None, None) as maps:
            assert maps is None
        with cli._worker_shared_maps(cli._parser().parse_args(["--no-share-receptor-maps"]), None, None) as maps:
            assert maps is None
        with pytest.raises(_shared_maps.SharedMapsUnavailable, match="export failed"):
            with cli._worker_shared_maps(cli._parser().parse_args(["--share-receptor-maps"]), None, None):
                pytest.fail("Forced sharing did not report failure")
    assert "using private maps (export failed)" in capsys.readouterr().err


def test_cli_workers_preserve_poses_and_report_invalid_inputs(tmp_path):
    """Check serial and concurrent outputs and preserve valid jobs when one ligand fails."""
    try:
        available = devices()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    if not available:
        pytest.skip("No OpenCL GPU")
    source = (EXAMPLE / "ligand.pdbqt").read_bytes()
    library = tmp_path / "ligands"
    library.mkdir()
    valid = [f"{index}.pdbqt" for index in range(8)] + ["ligand_测试.pdbqt"]
    for name in valid:
        (library / name).write_bytes(source)
    command = [
        sys.executable, "-m", "shoal", "--receptor", str(EXAMPLE / "receptor.pdbqt"),
        "--config", str(EXAMPLE / "box.txt"), "--ligand-dir", str(library),
        "--batch", "4", "--starts", "32", "--steps", "8", "--rounds", "1",
        "--finalists", "8", "--refine-steps", "4", "--num-modes", "1",
    ]
    env = dict(os.environ, PYTHONIOENCODING="ascii", PYTHONPATH=str(EXAMPLE.parents[1]))
    for name, settings in (("serial", ["--out-dir", "serial", "--workers", "1"]), ("docked", [])):
        result = subprocess.run([*command, *settings], cwd=tmp_path, env=env,
                                capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"with {1 if settings else 2} worker(s)" in result.stdout
        rows = _scores(tmp_path / name / "scores.csv")
        assert [Path(row["ligand"]).name for row in rows] == valid
        assert all(row["status"] == "ok" and row["best_score"] for row in rows)
    for name in valid:
        out = f"{Path(name).stem}_out.pdbqt"
        assert (tmp_path / "serial" / out).read_bytes() == (tmp_path / "docked" / out).read_bytes()

    invalid = library / "bad.pdbqt"
    invalid.write_text("invalid ligand\n", encoding="utf-8")
    result = subprocess.run([*command, "--out-dir", str(tmp_path / "partial")], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 1
    assert str(invalid) in result.stderr
    assert len(list((tmp_path / "partial").glob("*_out.pdbqt"))) == 9
    rows = _scores(tmp_path / "partial" / "scores.csv")
    assert len(rows) == 10
    failed = [row for row in rows if row["status"] != "ok"]
    assert len(failed) == 1 and Path(failed[0]["ligand"]) == invalid
    assert failed[0]["status"] == "input_error" and not failed[0]["best_score"]
