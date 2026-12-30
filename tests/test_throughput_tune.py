"""CPU-only coverage of the checkpointed search in the stream tuner."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from shoal import _stream_cli, autotune, cli


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "1iep"


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    """Keep CLI validation, index sampling and dispatch, replacing all device work."""
    ligands = tmp_path / "ligands"
    ligands.mkdir()
    for index in range(23):
        (ligands / f"{index:02d} α,1.prep.pdbqt").touch()
    monkeypatch.setenv("SHOAL_INDEX_CACHE", str(tmp_path / "index"))
    report = tmp_path / "pilot.json"
    args = [
        "autotune", "--throughput", "--backend", "cuda", "--warp-reduce",
        "--receptor", str(EXAMPLE / "receptor.pdbqt"), "--config", str(EXAMPLE / "box.txt"),
        "--ligand-dir", str(ligands), "--starts", "512", "--steps", "60", "--num-modes", "1",
        "--sample-size", "16", "--batch-sizes", "4", "--stream-counts", "4", "2", "3",
        "--report", str(report),
    ]
    run = SimpleNamespace(args=args, report=report, calls=[], samples=[], folders=[],
                          elapsed=0, devices=0, change=None)

    def device(selector, backend):
        """Stand in for discovery and record whether the preflight passed."""
        assert backend == "cuda"
        run.devices += 1
        return SimpleNamespace(name="simulated", driver_version="1")

    def screen(options, center, size, search, *, planned):
        """Move the same poses between checkpoint writers as stream scheduling changes."""
        assert options.throughput and options.tune_streams and not options.resume
        assert options.workers == 1 and options.streams > 0 and options.warp_reduce
        assert options.ligand_dir == ligands and options.num_modes == 1
        assert options.scoring == "vina" and options.seed == 42
        assert search == cli.Search(int(args[args.index("--starts") + 1]), 60, 3, 48, 54, staged=False)
        jobs = _stream_cli._trial_jobs(options, planned)
        summary = planned[1]
        assert summary == options.out_dir / "scores.csv"
        run.folders.append(options.out_dir)
        run.calls.append((options.batch, options.streams))
        run.samples.append([Path(source) for source, _ in jobs])
        run.elapsed += 1 if options.streams == 3 else options.streams
        if len(run.calls) == 2 and run.change == "failed first":
            return 1

        rows = []
        for index, (source, output) in enumerate(jobs):
            lane = (index + len(run.calls)) % 3
            root = options.out_dir if lane else options.out_dir / "parts"
            pose = root / f"part-{lane:02d}" / Path(output).name
            pose.parent.mkdir(parents=True, exist_ok=True)
            pose.write_bytes(Path(source).name.encode())
            path = pose if index != 1 else pose.relative_to(options.out_dir)
            rows.append([source, "-7.123456789", path, "ok", "", ""])

        if len(run.calls) == 2:  # First measured layout, after the warm-up.
            if run.change == "error":
                rows[0][3] = "write_error"
            elif run.change == "nonfinite":
                rows[0][1] = "nan"
            elif run.change == "empty":
                rows[0][2].write_bytes(b"")
        if len(run.calls) == 3 and run.change == "swapped":
            rows[0][2], rows[1][2] = rows[1][2], rows[0][2]
        if len(run.calls) == 3 and run.change == "outside":
            outside = tmp_path / rows[0][2].name
            outside.write_bytes(rows[0][2].read_bytes())
            rows[0][2] = outside
        if len(run.calls) == 5:  # First confirmation.
            if run.change == "score":
                rows[-1][1] = "-7.123456788"
            elif run.change == "pose":
                rows[-1][2].write_bytes(b"changed")
            elif run.change == "missing":
                rows[-1][2].unlink()
            elif run.change == "duplicate":
                rows[-1] = rows[0]

        with summary.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(cli._SCORE_COLUMNS)
            writer.writerows(rows)
        return 0

    def unexpected_worker(*args, **kwargs):
        pytest.fail("The throughput pilot launched a conventional worker")

    monkeypatch.setattr(cli, "_run_shard", unexpected_worker)
    monkeypatch.setattr(cli, "_run_workers", unexpected_worker)
    monkeypatch.setattr("shoal._cuda_pipeline.supported_platform", lambda: True)
    monkeypatch.setattr(_stream_cli, "check_host", lambda: None)
    monkeypatch.setattr(_stream_cli, "screen", screen)
    monkeypatch.setattr(autotune, "_device", device)
    monkeypatch.setattr(autotune, "perf_counter", lambda: run.elapsed)
    return run


def test_throughput_stream_grid():
    """Default to all twenty depths at each supported cap and skip unfilled layouts."""
    args = cli._parser(tuning=True).parse_args(["--throughput"])
    assert autotune._candidates(args, 2048) == [
        (1, cap, n) for cap in (16, 32, 64) for n in range(1, 21)
    ]
    assert autotune._candidates(args, 31) == [(1, 16, 1)]


def test_implicit_stream_sweep_on_small_library(pilot):
    """A single fitting layout can serve as reference and be timed three times."""
    args = pilot.args.copy()
    del args[args.index("--batch-sizes"):args.index("--report")]
    assert cli.main([*args, "--no-tune-streams"]) == 1
    assert not pilot.devices
    assert cli.main(args) == 0
    assert pilot.calls == [(16, 1)] * 4
    assert json.loads(pilot.report.read_bytes())["verification"]["compared_trials"] == 2


def test_throughput_trials_use_one_indexed_sample_and_fresh_outputs(pilot, capsys):
    """Verify all three finalists in reverse and forward rank order on the same sample."""
    assert cli.main(pilot.args) == 0
    assert pilot.calls[:2] == [(4, 2), (4, 2)]
    assert sorted(pilot.calls[1:4]) == [(4, 2), (4, 3), (4, 4)]
    assert pilot.calls[4:] == [(4, 4), (4, 2), (4, 3), (4, 3), (4, 2), (4, 4)]
    sample = pilot.samples[1]
    assert len(sample) == 16 and sample == sorted(set(sample))
    index, = (pilot.report.parent / "index").glob("*.json")
    assert json.loads(index.read_bytes()) == [f"{n:02d} α,1.prep.pdbqt" for n in range(23)]
    assert pilot.samples[0] == sample[:8] and all(row == sample for row in pilot.samples[1:])
    assert all(not folder.exists() for folder in pilot.folders)
    report = json.loads(pilot.report.read_bytes())
    assert report["search"]["throughput"] is True
    assert report["verification"] == {
        "reference": {"workers": 1, "batch": 4, "streams": 2}, "compared_trials": 8,
        "score_csv": "exact scores by ligand", "poses_per_trial": 16, "pose_files": "byte-identical",
    }
    assert report["recommendation"] == {"workers": 1, "batch": 4, "streams": 3, "ligands_per_second": 16}
    recommendation = capsys.readouterr().out.split("Recommended: ")[1]
    assert "--streams 3" in recommendation and "--throughput" in recommendation
    assert "--resume" not in recommendation


def test_third_fastest_can_win_by_median():
    """Exclude a failed layout and a slower fourth success, then include the first timing in each median."""
    candidates = [(1, 16, n) for n in (2, 1, 5, 3, 4)]
    seconds = {1: [1, 5, 4], 2: [None], 3: [3, 1, 20], 4: [8], 5: [2, 5, 6]}
    calls = []

    def trial(workers, batch, streams):
        calls.append(streams)
        return seconds[streams][calls.count(streams) - 1]

    winner, measurements = autotune._sweep(candidates, trial, 2048, throughput=True)
    assert calls == [2, 1, 5, 3, 4, 3, 5, 1, 1, 5, 3]
    assert winner == (1, 16, 3)
    assert {key[2]: times for key, times in measurements.items()} == seconds


def test_throughput_ties_and_failed_repeat():
    """Keep initial order for ties, finish both passes and require three successful timings."""
    candidates = [(1, 32, n) for n in (4, 3, 2, 1)]
    calls = []

    def trial(workers, batch, streams):
        calls.append(streams)
        return None if len(calls) == 7 else 1

    winner, measurements = autotune._sweep(candidates, trial, 2048, throughput=True)
    assert calls == [4, 3, 2, 1, 2, 3, 4, 4, 3, 2]
    assert measurements[1, 32, 4] == [1, None, 1]
    assert winner == (1, 32, 3)


def test_first_successful_stream_is_reference(pilot):
    """A failed layout supplies neither the baseline nor a timing for the winner."""
    pilot.change = "failed first"
    assert cli.main(pilot.args) == 0
    report = json.loads(pilot.report.read_bytes())
    assert report["trials"][0]["wall_seconds"] == [None]
    assert report["verification"]["reference"]["streams"] == pilot.calls[2][1]
    assert report["verification"]["compared_trials"] == 5


@pytest.mark.parametrize("change", [
    "error", "nonfinite", "empty", "swapped", "outside", "score", "pose", "missing", "duplicate",
])
def test_inconsistent_throughput_results_stop_tuning(pilot, change, capsys):
    """Reject corrupt references, incorrect pairings and changed confirmations."""
    pilot.change = change
    assert cli.main(pilot.args) == 1
    assert "Recommended:" not in capsys.readouterr().out
    assert not pilot.report.exists() and all(not folder.exists() for folder in pilot.folders)


@pytest.mark.parametrize("extra", [
    ["--worker-counts", "1"], ["--no-tune-streams"], ["--starts", "1024", "--steps", "120"], ["--steps", "61"],
    ["--rounds", "2"], ["--finalists", "47"], ["--refine-steps", "55"], ["--staged"],
    ["--backend", "opencl"], ["--num-modes", "2"], ["--scoring", "vinardo"],
    ["--batch-sizes", "65"], ["--ligand", "extra.pdbqt"], ["--ligand-index", "index.txt"],
])
def test_ineligible_throughput_never_falls_back(pilot, extra):
    """Fail before device selection for incompatible search or scheduling options."""
    assert cli.main([*pilot.args, *extra]) == 1
    assert not pilot.devices and not pilot.calls and not pilot.report.exists()


def test_missing_warp_or_native_host_cannot_use_workers(pilot, monkeypatch):
    """Require the production CUDA path even without an explicit --tune-streams."""
    args = pilot.args.copy()
    del args[args.index("--stream-counts"):args.index("--report")]
    args.remove("--warp-reduce")
    assert cli.main(args) == 1

    def missing():
        raise ValueError("no native host")

    monkeypatch.setattr(_stream_cli, "check_host", missing)
    assert cli.main([*args, "--warp-reduce"]) == 1
    assert not pilot.devices and not pilot.calls


@pytest.mark.parametrize("folder", [".", ".shoal", "part-01", "part-01/nested"])
def test_report_cannot_enter_checkpoint_before_device_discovery(pilot, folder, capsys):
    root = pilot.report.parent / "screen"
    journal = root / ".shoal" / "results.sqlite"
    journal.parent.mkdir(parents=True)
    journal.write_bytes(b"checkpoint")
    report = root / folder / "report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    for mode in ([], ["--standard"], ["--throughput"]):
        args = [flag for flag in pilot.args if flag != "--throughput"]
        assert cli.main([*args, *mode, "--report", str(report)]) == 1
        assert "checkpoint" in capsys.readouterr().err
        assert not pilot.devices and not pilot.calls and not report.exists()
        assert journal.read_bytes() == b"checkpoint"


def test_tuner_rejects_abbreviations(pilot):
    with pytest.raises(SystemExit) as exc:
        cli.main(["autotune", "--stream-cou", "1"])
    assert exc.value.code == 2 and not pilot.devices


@pytest.mark.parametrize("starts", [128, 512, 1024])
def test_automatic_tuner_preserves_requested_stream_grid(pilot, capsys, starts):
    """Tune an eligible budget without changing the requested search size."""
    pilot.args[pilot.args.index("--starts") + 1] = str(starts)
    args = [flag for flag in pilot.args if flag not in ("--throughput", "--warp-reduce")]
    assert cli.main(args) == 0
    assert set(pilot.calls) == {(4, 2), (4, 3), (4, 4)}
    report = json.loads(pilot.report.read_bytes())
    assert report["search"]["throughput"] and report["search"]["warp_reduce"]
    log = capsys.readouterr()
    assert "Automatically selected --throughput" in log.err
    flags = log.out.split("Recommended: ")[1]
    assert f"--starts {starts} --steps 60" in flags
    assert "--throughput" in flags and "--warp-reduce" in flags and "--standard" not in flags


@pytest.mark.parametrize("extra", [["--resume"], ["--stream-counts", "0"], ["--stream-counts", "21"]])
def test_no_resume_or_invalid_depth(pilot, extra):
    """The tuner always starts new trials at a positive, supported stream count."""
    with pytest.raises(SystemExit) as failure:
        cli.main([*pilot.args, *extra])
    assert failure.value.code == 2 and not pilot.devices
