"""CPU-only checks for the high-throughput CUDA stream search. No CUDA bindings are needed."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from shoal import _cuda_pipeline as pipeline
from shoal.engine import Search, _mutate, _random_states


def test_supported_automatic_search_budgets():
    """Keep the documented automatic budgets in sync with the release validation."""
    assert set(pipeline._AUTO_THROUGHPUT_BUDGETS) == {
        (128, 60), (256, 60), (512, 60), (1024, 60), (2048, 60), (2048, 120), (8192, 120)
    }


def _session():
    """Supply the session properties used before dispatch without opening a device."""
    return SimpleNamespace(
        _resident=True, scoring="vina", _flex=None, _scoring_label=None, _rank_on_gpu=True,
        batched_select=True, sort_batches=True, _gpu_seconds=None, _build_options=["-DSHOAL_WARP_REDUCE"],
        _stream_contacts=object(), _api=Mock(), context=Mock(), prepare_maps=Mock(), program=object(),
        _source=Path(pipeline.__file__).with_name("docking.cl").read_text(encoding="utf-8"),
    )


@pytest.mark.parametrize("starts,steps", pipeline._STREAM_BUDGETS)
def test_throughput_budget(monkeypatch, starts, steps):
    """All standard fixed stream budgets also support high-throughput search."""
    monkeypatch.setattr(pipeline, "supported_platform", lambda: True)
    session = _session()
    search = Search(starts=starts, steps=steps)
    pipeline._validate(session, search, 42, 64, 1)
    pipeline._validate(session, search, 42, 64, 20, throughput=True)


def test_unsupported_throughput_budget(monkeypatch):
    """The 1,024-start extension only covers 60 steps."""
    monkeypatch.setattr(pipeline, "supported_platform", lambda: True)
    session = _session()
    search = Search(starts=1024, steps=120)
    with pytest.raises(ValueError, match="search budget"):
        next(pipeline.stream_jobs(session, [], search, 42, 64, 1, throughput=True))
    session.prepare_maps.assert_not_called()


@pytest.mark.parametrize("options", [{"rounds": 2}, {"finalists": 32}, {"refine_steps": 60},
                                     {"staged": True}, {"staged": "auto"}])
def test_throughput_refinement(monkeypatch, options):
    """The throughput search still requires the original fixed refinement settings."""
    monkeypatch.setattr(pipeline, "supported_platform", lambda: True)
    search = Search(starts=512, steps=60, **options)
    with pytest.raises(ValueError, match="search budget"):
        pipeline._validate(_session(), search, 42, 64, 1, throughput=True)


@pytest.mark.parametrize("torsions", [0, 8, 32])
@pytest.mark.parametrize("throughput", [False, True])
@pytest.mark.parametrize("starts", [128, 512, 1024])
def test_stream_draws(torsions, throughput, starts):
    """Check parent rank, perturbations, fresh states and RNG position after every round."""
    center, size = np.zeros(3), np.full(3, 20.0)
    stream, control = np.random.default_rng(42), np.random.default_rng(42)
    for rng in (stream, control):
        _random_states(rng, starts, center, size, torsions)
    if throughput:
        count, scales = starts // 4, [(2.0, 0.75), (1.4, 0.5), (1.0, 0.4)]
    else:
        count, scales = starts // 2, [(1.8, 0.65), (0.9, 0.36), (1.8, 0.65)]
    history = ()
    for parents, (radius, angle) in zip((48, 1, 23), scales, strict=True):
        history += (parents,)
        table = pipeline._draw_table(stream, starts, center, size, torsions, history, throughput=throughput)
        ranks = control.choice(parents, size=(6 if throughput else 1, count)).min(axis=0)
        # Mutating the identity pose exposes the translation, quaternion and torsion deltas.
        deltas = np.zeros((count, 7 + torsions), np.float64)
        deltas[:, 6] = 1
        _mutate(control, deltas, radius, angle)
        fresh = _random_states(control, starts // 16, center, size, torsions)
        assert table.shape == (count + starts // 16, 8 + torsions)
        np.testing.assert_array_equal(table[:count, 0], ranks)
        np.testing.assert_array_equal(table[:count, 1:], deltas)
        np.testing.assert_array_equal(table[count:, 1:], fresh)
        assert stream.bit_generator.state == control.bit_generator.state


def test_private_program_options(monkeypatch):
    """Reuse modules within one call, keeping the session and subsequent strict calls clean."""
    monkeypatch.setattr(pipeline, "supported_platform", lambda: True)
    monkeypatch.setattr(pipeline, "_memory_budget", lambda *args: 0)
    monkeypatch.setattr(pipeline, "_Stream", lambda *args: object())
    session = _session()
    search = Search(starts=512, steps=60)
    program = session._api.Program
    for kwargs in ({}, {"throughput": True}, {}):
        assert list(pipeline.stream_jobs(session, [], search, 42, 64, 2, **kwargs)) == []
    assert program.call_count == 3
    for call in program.call_args_list:
        assert call.args[1].startswith("#define SHOAL_PACKED_CONTACTS\n")
    flags = [call.kwargs["options"] for call in program.return_value.build.call_args_list]
    strict = ["-DSHOAL_WARP_REDUCE", "-DSHOAL_CUDA_PIPELINE"]
    grid = "-DSHOAL_GRID_STEPS=60"
    assert flags == [[*strict, grid], [*strict, "-DSHOAL_THROUGHPUT", grid], [*strict, grid]]
    assert session._build_options == ["-DSHOAL_WARP_REDUCE"]


@pytest.mark.parametrize("throughput,mutations", [(False, 256), (True, 128)])
def test_child_launch_sizes(throughput, mutations):
    """The descriptor offsets and launch must include exactly the rows generated per parent set."""
    lane = pipeline._Lane.__new__(pipeline._Lane)
    lane._throughput = throughput
    lane.search = Search(starts=512, steps=60)
    lane.seed = 42
    lane.center, lane.size = np.zeros(3), np.full(3, 20.0)
    lane.draws, lane.rng_states = {}, {}
    lane.program = Mock()
    lane.queue = object()
    lane._read_buffer = Mock(side_effect=[SimpleNamespace(pointer=100), SimpleNamespace(pointer=200), object()])
    lane._slot = Mock()
    _, sizes = lane._children(object(), 1024, [7, 15], [48, 1], [(), ()])
    assert sizes == [48 + mutations + 32, 1 + mutations + 32]
    lane._slot.assert_called_once_with("input", 4 * (7 * sizes[0] + 15 * sizes[1]))
    args = lane.program.seed_children.call_args.args
    assert args[1] == (sizes[0], 2)
    first, second, plan = [call.args[0] for call in lane._read_buffer.call_args_list]
    assert first.shape == (mutations + 32, 8)
    assert second.shape == (mutations + 32, 16)
    np.testing.assert_array_equal(plan, [[100, 0, 48, 7], [200, 7 * sizes[0], 1, 15]])
    assert args[-2:] == (mutations, 32)


@pytest.mark.parametrize("starts,steps", pipeline._THROUGHPUT_BUDGETS)
def test_scaled_population(monkeypatch, starts, steps):
    """Each supported search must fit the reseeded poses into its initial allocation."""
    monkeypatch.setattr(pipeline, "supported_platform", lambda: True)
    session = _session()
    search = Search(starts=starts, steps=steps)
    pipeline._validate(session, search, 42, 32, 1, throughput=True)
    assert pipeline._offspring_counts(starts, True) == (starts // 4, starts // 16)
    assert pipeline._offspring_counts(starts, False) == (starts // 2, starts // 16)
    assert 48 + sum(pipeline._offspring_counts(starts, True)) <= starts
    if (starts, steps) not in pipeline._STREAM_BUDGETS:
        with pytest.raises(ValueError, match="search budget"):
            pipeline._validate(session, search, 42, 32, 1)


def test_chunked_grid_alignment():
    """Each split needs full eight-pose blocks or the branch-safe generic kernel."""
    for shape in ((32, 8), (48, 12)):
        assert pipeline._full_grid(shape, [8192, 8192], 512, False, chunked=True)
        assert not pipeline._full_grid(shape, [8192, 8192], 513, False, chunked=True)
        assert not pipeline._full_grid(shape, [2621, 2608], 512, False, chunked=True)
        assert not pipeline._full_grid(shape, [8192, 8192], 512, True, chunked=True)

@pytest.mark.parametrize("starts,steps", pipeline._THROUGHPUT_BUDGETS)
def test_grid_steps_are_compiled_per_search(monkeypatch, starts, steps):
    """Generic and packed refinement must both use the requested grid step count."""
    monkeypatch.setattr(pipeline, "supported_platform", lambda: True)
    monkeypatch.setattr(pipeline, "_memory_budget", lambda *args: 0)
    monkeypatch.setattr(pipeline, "_Stream", lambda *args: object())
    session = _session()
    search = Search(starts=starts, steps=steps)
    assert not list(pipeline.stream_jobs(session, [], search, 42, 32, 1, throughput=True))
    flags = session._api.Program.return_value.build.call_args.kwargs["options"]
    assert [f for f in flags if f.startswith("-DSHOAL_GRID_STEPS=")] == [f"-DSHOAL_GRID_STEPS={steps}"]
