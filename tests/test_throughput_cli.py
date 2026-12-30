"""CPU-only CLI checks for throughput search, full-directory indexing and recovery."""

import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

from shoal import _cuda_pipeline, _durable, _stream_cli, cli, ligand_index
from shoal.engine import Pose, Result
from shoal.structure import read_ligand


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/1iep"
COMMON = ["--backend", "cuda", "--warp-reduce", "--starts", "512", "--steps", "60",
          "--num-modes", "1", "--receptor", str(EXAMPLE / "receptor.pdbqt"),
          "--config", str(EXAMPLE / "box.txt")]


@pytest.fixture
def screen(tmp_path, monkeypatch):
    """Use real CPU parsing, checkpointing and CSV output with synthetic stream results."""
    directory, out = tmp_path / "input library", tmp_path / "results"
    directory.mkdir()
    ligand = (EXAMPLE / "ligand.pdbqt").read_bytes()
    for name in ("z.pdbqt", "a.pdbqt", "part.3.pdbqt", "x y.pdbqt", "ligand-\u03b2.pdbqt"):
        (directory / name).write_bytes(ligand)
    flags = [*COMMON, "--ligand-dir", str(directory), "--out-dir", str(out)]
    run = SimpleNamespace(directory=directory, out=out, flags=flags,
                          args=[*flags, "--throughput", "--streams", "3"],
                          sessions=[], calls=[], returned=[], fail_after=None, closed=0)

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected device access or conventional dispatch")

    def session(args, center, size, *, stream_contacts):
        run.sessions.append((args.workers, args.batch, args.streams, stream_contacts))
        return SimpleNamespace(prepare_maps=lambda: None, prepare_ligand=read_ligand,
                               _shape_for=lambda atoms, torsions: (atoms, torsions))

    def stream_jobs(session, groups, search, seed, batch, streams, **kwargs):
        """Reuse input coordinates, exercising the CLI without creating a CUDA lane."""
        run.calls.append((search, seed, batch, streams, kwargs))
        try:
            for group in groups:
                docked = []
                for parsed, source, _ in group:
                    run.returned.append(Path(source).name)
                    pose = Pose(parsed.coords, -7.125, -7.125, 0., 0., 0.)
                    docked.append(Result(parsed, [pose], {"total": 0., "maps": 0.}))
                yield group, docked
                if run.fail_after and len(run.returned) >= run.fail_after:
                    raise KeyboardInterrupt
        finally:
            run.closed += 1

    monkeypatch.setenv("SHOAL_INDEX_CACHE", str(tmp_path / "index"))
    monkeypatch.delenv("SHOAL_CUDA_POSES_PER_BLOCK", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(cli, "devices", forbidden)
    monkeypatch.setattr(cli, "DockingSession", forbidden)
    monkeypatch.setattr(cli, "_run_shard", forbidden)
    monkeypatch.setattr(cli, "_run_workers", forbidden)
    monkeypatch.setattr(cli, "_open_session", session)
    monkeypatch.setattr(_stream_cli, "host_available", lambda: True)
    monkeypatch.setattr(_stream_cli, "host_window", lambda jobs: [None] * len(jobs))
    monkeypatch.setattr(_stream_cli, "host_save_many", lambda block: [0] * len(block))
    monkeypatch.setattr(_durable, "_library", lambda: None)
    monkeypatch.setattr(_cuda_pipeline, "supported_platform", lambda: True)
    monkeypatch.setattr(_cuda_pipeline, "stream_jobs", stream_jobs)
    return run


@pytest.mark.parametrize("starts", [512, 1024])
def test_defaults_and_standard_stream_output(screen, starts):
    """Explicit standard search retains the positional API and flat writer."""
    args = cli._parser().parse_args([])
    assert not args.throughput and not args.standard and not args.resume
    assert (args.backend, args.workers, args.batch, args.streams) == ("opencl", 7, 16, 0)
    assert (args.starts, args.steps, args.num_modes) == (2048, 60, 9)
    assert cli.main([*screen.flags, "--starts", str(starts), "--standard", "--streams=1", "--quiet"]) == 0
    assert screen.calls[0][-1] == {}
    assert len(list(screen.out.glob("*_out.pdbqt"))) == 5
    assert not (screen.out / ".shoal").exists()


@pytest.mark.parametrize("bad", [
    ["--streams", "0"], ["--workers", "2"], ["--backend", "opencl"], ["--staged"],
    ["--auto-stage"], ["--no-shapes"], ["--no-sort-batches"], ["--share-receptor-maps"],
    ["--starts", "1024", "--steps", "120"], ["--starts", "128", "--steps", "120"],
    ["--starts", "64"], ["--steps", "120"], ["--num-modes", "2"],
    ["--rounds", "0"], ["--finalists", "32"], ["--refine-steps", "10"], ["--seed", "-1"],
    ["--batch", "65"], ["--batch", "1"], ["--scoring", "vinardo"], ["--flex", "side.pdbqt"],
    ["--vina-weights", "1", "2", "3", "4", "5"], ["--gnina-rescore"], ["--list-devices"],
    ["--ligand", "other.pdbqt"], ["--ligand-index", "inputs.txt"], ["--overwrite"],
    ["--summary", "other.csv"], ["--resume", "--overwrite"],
])
def test_incompatible_options_fail_before_startup(screen, bad, capsys):
    """Reject invalid schedules and layout overrides without starting either search."""
    assert cli.main([*screen.args, *bad]) == 1
    assert "--" in capsys.readouterr().err
    assert not screen.sessions and not screen.out.exists()


@pytest.mark.parametrize("omit", ["--streams", "--ligand-dir", "--out-dir", "--warp-reduce"])
def test_missing_required_flags(screen, omit, capsys):
    """The opt-in search cannot inherit a zero stream count or a default output directory."""
    args = screen.args.copy()
    pos = args.index(omit)
    del args[pos:pos + (1 if omit == "--warp-reduce" else 2)]
    assert cli.main(args) == 1
    assert omit in capsys.readouterr().err
    assert not screen.sessions and not screen.out.exists()


@pytest.mark.parametrize("extra", [
    ["--thro"], ["--resu"], ["--stand"], ["--work", "1"], ["--stream=3"],
    ["--resume", "--work=1"], ["--resume", "--stream", "3"], ["--throughput", "--bat=32"],
])
def test_no_abbreviations(screen, extra, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([*screen.flags, *extra])
    assert exc.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err
    assert not screen.sessions and not screen.out.exists()


def test_resume_guard_and_exclusive_destination(screen, capsys):
    """Never start over on an invalid resume, or adopt an existing output directory."""
    for flags in (["--standard"], ["--streams", "0"], ["--workers", "2"]):
        assert cli.main([*screen.flags, *flags, "--resume"]) == 1
        assert "--throughput" in capsys.readouterr().err
    for flags in (screen.flags, screen.args):
        assert cli.main([*flags, "--resume"]) == 1
        assert "checkpoint" in capsys.readouterr().err
    assert not screen.out.exists()
    screen.out.mkdir()
    for flags in (screen.flags, [*screen.flags, "--streams=1"], screen.args):
        assert cli.main([*flags, "--quiet"]) == 1
        message = capsys.readouterr().err
        assert "fresh" in message and "--resume" in message
        if "--throughput" not in flags:
            assert "--standard" in message
    assert not screen.sessions and not list(screen.out.iterdir())
    assert cli.main([*screen.flags, "--standard", "--streams=1", "--quiet"]) == 0
    assert "Using --standard search" in capsys.readouterr().err
    assert screen.calls[0][-1] == {}


@pytest.mark.parametrize("tuning", [False, True])
def test_search_modes_are_exclusive(tuning):
    with pytest.raises(SystemExit) as exc:
        cli._parser(tuning=tuning).parse_args(["--standard", "--throughput"])
    assert exc.value.code == 2


@pytest.mark.parametrize("starts,steps", _cuda_pipeline._THROUGHPUT_BUDGETS)
def test_manual_throughput_budgets(screen, starts, steps, capsys):
    assert cli.main([*screen.args, "--starts", str(starts), "--steps", str(steps), "--quiet"]) == 0
    assert "Using --throughput search" in capsys.readouterr().err
    search, _, batch, streams, kwargs = screen.calls[0]
    assert (search.starts, search.steps) == (starts, steps)
    assert (batch, streams, kwargs) == (64, 3, {"throughput": True})


@pytest.mark.parametrize("extra,batch,streams", [
    ([], 32, 3), (["--starts", "128"], 32, 3), (["--starts", "1024"], 32, 3),
    (["--workers=1", "--batch=16"], 16, 3), (["--batch", "4"], 4, 3),
    (["--warp-reduce", "--streams=2"], 64, 2),
])
def test_auto_throughput_and_resume(screen, extra, batch, streams, capsys):
    args = [flag for flag in screen.flags if flag != "--warp-reduce"] + extra
    assert cli.main(args) == 0
    assert "Automatically selected --throughput" in capsys.readouterr().err
    assert screen.sessions == [(1, batch, streams, True)]
    assert screen.calls[0][-1] == {"throughput": True}
    assert (screen.out / ".shoal/results.sqlite").is_file()
    scores = (screen.out / "scores.csv").read_bytes()
    assert cli.main([*args, "--resume", "--quiet"]) == 0
    log = capsys.readouterr()
    assert not log.out and "Automatically selected --throughput" in log.err and "--standard" in log.err
    assert len(screen.sessions) == 1 and (screen.out / "scores.csv").read_bytes() == scores


def test_auto_interruption_cannot_be_adopted_by_standard_output(screen, capsys):
    args = [*screen.flags, "--batch", "2"]
    screen.fail_after = 2
    assert cli.main(args) == 130
    assert not (screen.out / "scores.csv").exists()
    for flags in ([], ["--standard"], ["--overwrite"], ["--streams", "1"]):
        assert cli.main([*args, *flags]) == 1
        assert "checkpoint" in capsys.readouterr().err
    screen.fail_after = None
    for change in (["--batch=3"], ["--streams=2"]):
        assert cli.main([*args, "--resume", *change]) == 1
        assert "checkpoint" in capsys.readouterr().err
        assert len(screen.sessions) == 1 and not (screen.out / "scores.csv").exists()
    assert cli.main([*args, "--resume", "--workers=1", "--streams=3"]) == 0
    assert screen.returned == [p.name for p in sorted(screen.directory.glob("*.pdbqt"))]


def test_standard_overwrite_cannot_replace_checkpoint_files(screen, capsys):
    assert cli.main(screen.flags) == 0
    args = [*COMMON, "--standard", "--overwrite", "--ligand", str(screen.directory / "a.pdbqt")]
    pose = next(screen.out.rglob("*.pdbqt"))
    for dest in (pose, screen.out / ".shoal/results.sqlite", screen.out / "scores.csv"):
        original = dest.read_bytes()
        for flag in ("--out", "--summary"):
            assert cli.main([*args, flag, str(dest)]) == 1
            assert "checkpoint" in capsys.readouterr().err
            assert dest.read_bytes() == original
    assert cli.main([*screen.flags, "--resume"]) == 0


@pytest.mark.parametrize("extra", [
    ["--workers=2"], ["--workers=7"], ["--starts=128"], ["--starts=8192", "--steps=120"],
])
def test_standard_stream_rejects_incompatible_schedule(screen, extra):
    assert cli.main([*screen.flags, "--standard", "--streams=1", *extra]) == 1
    assert not screen.sessions and not screen.out.exists()


@pytest.mark.parametrize("starts,steps", _cuda_pipeline._THROUGHPUT_BUDGETS)
def test_auto_schedule_uses_pipeline_allowlist(screen, monkeypatch, starts, steps, capsys):
    seen = []
    monkeypatch.setattr(cli, "_plan_outputs", lambda *a: ([], None))
    monkeypatch.setattr(cli, "_dispatch", lambda options, *a: seen.append(options) or 0)
    args = [*screen.flags, "--starts", str(starts), "--steps", str(steps), "--quiet"]
    assert cli.main(args) == 0
    message = capsys.readouterr().err
    if (starts, steps) in _cuda_pipeline._AUTO_THROUGHPUT_BUDGETS:
        assert not seen and "Automatically selected --throughput" in message
        assert screen.sessions == [(1, 32, 1 if starts == 8192 else 3, True)]
    else:
        assert not screen.sessions and "Using --standard search" in message
        assert len(seen) == 1 and not seen[0].throughput and seen[0].streams == 0


@pytest.mark.parametrize("extra", [
    ["--standard"], ["--workers=7"], ["--workers", "2"], ["--streams=0"], ["--streams", "0"],
    ["--overwrite"], ["--summary", "other.csv"], ["--out", "pose.pdbqt"], ["--staged"],
    ["--auto-stage"], ["--scoring", "vinardo"], ["--num-modes", "9"], ["--flex", "side.pdbqt"],
    ["--rounds", "2"], ["--finalists", "32"], ["--refine-steps", "10"], ["--no-shapes"],
    ["--no-sort-batches"], ["--ligand", "other.pdbqt"], ["--ligand-index", "index.txt"],
    ["--starts", "1024", "--steps", "120"], ["--steps", "120"], ["--backend", "opencl"], ["--batch", "1"],
])
def test_auto_preserves_worker_intent(screen, monkeypatch, extra):
    args = [flag for flag in screen.flags if flag != "--warp-reduce"]
    if "--out" in extra:
        del args[-2:]
    seen = []
    monkeypatch.setattr(cli, "_plan_outputs", lambda *a: ([], None))
    monkeypatch.setattr(cli, "_dispatch", lambda options, *a: seen.append(options) or 0)
    assert cli.main([*args, *extra]) == 0
    options, = seen
    assert not options.throughput and not options.warp_reduce and options.streams == 0
    assert options.workers == (2 if "--workers" in extra else 7)
    assert options.batch == (1 if "--batch" in extra else 16)


@pytest.mark.parametrize("reason", ["host", "platform", "override"])
def test_auto_ineligible_keeps_standard_defaults(screen, monkeypatch, reason):
    if reason == "host":
        monkeypatch.setattr(_stream_cli, "host_available", lambda: False)
    elif reason == "platform":
        monkeypatch.setattr(_cuda_pipeline, "supported_platform", lambda: False)
    elif reason == "override":
        monkeypatch.setenv("SHOAL_CUDA_POSES_PER_BLOCK", "2")
    seen = []
    monkeypatch.setattr(cli, "_plan_outputs", lambda *a: ([], None))
    monkeypatch.setattr(cli, "_dispatch", lambda options, *a: seen.append(options) or 0)
    assert cli.main(screen.flags) == 0
    options, = seen
    assert not options.throughput and options.warp_reduce
    assert (options.workers, options.batch, options.streams) == (7, 16, 0)
    assert cli.main(screen.args) == 1
    assert len(seen) == 1 and not screen.sessions


def test_full_directory_and_completed_resume(screen):
    """Refresh a stale index, keep CSV order, and repair files without a second session."""
    ligand_index.directory_ligands(screen.directory)
    new = screen.directory / "added.pdbqt"
    new.write_bytes((screen.directory / "a.pdbqt").read_bytes())
    expected = sorted(screen.directory.glob("*.pdbqt"))
    assert cli.main(screen.args) == 0
    assert screen.sessions == [(1, 64, 3, True)]
    search, seed, batch, streams, options = screen.calls[0]
    assert (seed, batch, streams, options) == (42, 64, 3, {"throughput": True})
    assert (search.starts, search.steps, search.staged) == (512, 60, False)
    assert (search.rounds, search.finalists, search.refine_steps) == (3, 48, 54)
    index = ligand_index._index_path(screen.directory)
    assert json.loads(index.read_bytes()) == [p.name for p in expected]
    summary = screen.out / "scores.csv"
    with summary.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [row["ligand"] for row in rows] == list(map(str, expected))
    assert all(row["status"] == "ok" and float(row["best_score"]) == -7.125 for row in rows)
    poses = [Path(row["pose_path"]) for row in rows]
    assert set(poses) == set(screen.out.rglob("*.pdbqt"))
    assert all(p.parent.name.startswith("part-") for p in poses)
    payload = poses[0].read_bytes()
    poses[0].unlink()
    assert cli.main([*screen.args, "--resume", "--quiet"]) == 0
    assert poses[0].read_bytes() == payload
    assert len(screen.sessions) == len(screen.calls) == 1


def test_interruption_and_partial_resume(screen):
    """Commit before exit, reject changed settings, and skip exactly the committed prefix."""
    args = [*screen.args, "--batch", "2"]
    screen.fail_after = 2
    assert cli.main(args) == 130
    assert screen.closed == 1 and len(screen.returned) == 2
    assert (screen.out / ".shoal/results.sqlite").is_file()
    assert not (screen.out / "scores.csv").exists()
    screen.fail_after = None
    assert cli.main([*args, "--resume", "--seed", "9"]) == 1
    assert len(screen.sessions) == 1
    assert cli.main([*args, "--resume"]) == 0
    assert screen.returned == [p.name for p in sorted(screen.directory.glob("*.pdbqt"))]
    assert len(screen.sessions) == screen.closed == 2


def test_resume_rechecks_directory_membership(screen, capsys):
    """An uncommitted rename must invalidate the run even with a cached index of equal size."""
    args = [*screen.args, "--batch", "2"]
    screen.fail_after = 2
    assert cli.main(args) == 130
    (screen.directory / "z.pdbqt").rename(screen.directory / "renamed.pdbqt")
    assert cli.main([*args, "--resume"]) == 1
    assert "checkpoint" in capsys.readouterr().err
    assert len(screen.sessions) == 1 and not (screen.out / "scores.csv").exists()


def test_bad_ligand_prevents_successful_summary(screen, capsys):
    """Do not publish a partial success when one ligand cannot be parsed."""
    (screen.directory / "broken.pdbqt").write_text("invalid")
    assert cli.main(screen.args) == 1
    assert "Could not prepare 1 ligand" in capsys.readouterr().err
    assert len(screen.returned) == 5
    assert not (screen.out / "scores.csv").exists()


def test_commit_failure_reaches_cli(screen, monkeypatch, capsys):
    """A failed asynchronous commit cannot publish a successful score report."""
    def fail(*args):
        raise RuntimeError("checkpoint failure")

    monkeypatch.setattr(_durable.Results, "save_many", fail)
    assert cli.main([*screen.args, "--batch", "2"]) == 1
    assert "checkpoint failure" in capsys.readouterr().err
    assert screen.closed == 1 and not (screen.out / "scores.csv").exists()


@pytest.mark.parametrize("starts", [128, 512])
def test_throughput_pilot_uses_planned_subset(screen, monkeypatch, tmp_path, starts):
    """Run the tuner's real temporary output path, comparing only streamed results."""
    from shoal import autotune

    gpu = SimpleNamespace(name="fake", driver_version="test")
    monkeypatch.setattr(autotune, "_device", lambda *args: gpu)
    report = tmp_path / "tuning.json"
    args = ["autotune", *COMMON, "--starts", str(starts), "--throughput", "--ligand-dir", str(screen.directory),
            "--sample-size", "4", "--stream-counts", "1", "2", "--batch-sizes", "2",
            "--report", str(report)]
    assert cli.main(args) == 0
    assert {call[3] for call in screen.calls} == {1, 2}
    assert {call[0].starts for call in screen.calls} == {starts}
    assert all(call[-1] == {"throughput": True} for call in screen.calls)
    assert len(screen.returned) == 4 * len(screen.calls)
    assert json.loads(report.read_bytes())["search"]["throughput"] is True
    assert not screen.out.exists()


def test_throughput_requires_specialized_kernels(screen, monkeypatch, capsys):
    """A process-level kernel override must never bypass the checkpoint search."""
    monkeypatch.setenv("SHOAL_CUDA_POSES_PER_BLOCK", "2")
    for args in (screen.args, [*screen.args, "--resume"]):
        assert cli.main(args) == 1
        assert "SHOAL_CUDA_POSES_PER_BLOCK" in capsys.readouterr().err
        assert not screen.sessions
