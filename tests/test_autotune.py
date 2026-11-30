"""Regression coverage for opt-in scheduling calibration."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from shoal import autotune, cli

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "1iep"


@pytest.mark.parametrize("backend", ["opencl", "cuda"])
def test_autotune_reuses_one_sample_and_recommends_confirmed_setting(
    tmp_path, monkeypatch, capsys, backend
):
    """Keep the search fixed and reject a fast candidate with missing poses."""
    ligands = tmp_path / "ligands"
    ligands.mkdir()
    for index in range(9):
        (ligands / f"{index}.pdbqt").touch()

    samples = []
    times = iter(range(0, 100))
    report = tmp_path / "tune.json"
    def select_device(selector, selected_backend):
        """Ensure that the tuner discovers devices through the requested API."""
        assert selected_backend == backend
        return SimpleNamespace(name="test GPU", driver_version="1")

    monkeypatch.setattr(autotune, "_device", select_device)
    monkeypatch.setattr(autotune, "perf_counter", lambda: next(times))

    def dispatch(args, center, size, shards, search, num_modes, gnina, summary):
        """Give each measured candidate a predictable duration without opening a GPU."""
        jobs = [job for shard in shards for job in shard]
        assert args.backend == backend
        assert search.starts == 32 and search.steps == 8 and search.staged
        assert len(shards) == args.workers
        if len(jobs) > 8:
            samples.append([path for path, _ in jobs])
        if args.workers == 1 and args.batch == 2:
            return 0
        for _, path in jobs:
            path.touch()
        if args.workers == 1 and args.batch == 1:
            next(times)
        return 0

    monkeypatch.setattr(autotune, "_dispatch", dispatch)
    args = [
        "autotune", "--backend", backend, "--receptor", str(EXAMPLE / "receptor.pdbqt"),
        "--config", str(EXAMPLE / "box.txt"),
        "--ligand-dir", str(ligands), "--sample-size", "9", "--worker-counts", "1", "2",
        "--batch-sizes", "1", "2", "--starts", "32", "--steps", "8", "--finalists", "8",
        "--num-modes", "1", "--staged", "--report", str(report),
    ]
    assert cli.main(args) == 0
    assert len(samples) == 8
    assert all(sample == sorted(ligands.glob("*.pdbqt")) for sample in samples)
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["backend"] == backend
    assert result["recommendation"] == {"workers": 2, "batch": 1, "ligands_per_second": 9.0}
    assert any(row["wall_seconds"] == [None] for row in result["trials"])
    assert "Recommended: --workers 2 --batch 1" in capsys.readouterr().out
    prior = report.read_bytes()
    assert cli.main(args) == 1
    assert report.read_bytes() == prior


def test_autotune_rejects_batch_dependent_staging():
    """Require an execution-only comparison with fixed search behavior."""
    with pytest.raises(SystemExit) as failure:
        cli.main(["autotune", "--auto-stage"])
    assert failure.value.code == 2
