# Tune CUDA streams on one GPU

[Set up CUDA](../README.md#1-set-up-cuda). For a precompiled
bundle, use `.\shoal.exe` on Windows or `./shoal` on Linux in place of
`shoal`. From source, use `shoal` or `python -m shoal`.

Use the same search budget for the pilot and the full screen. Throughput tuning with `--starts 128 --steps 60` requires v1.3.0 or later. With `--starts 1024 --steps 60`, it requires v1.2.0 or later. Check that the recommendation includes `--throughput`. To reproduce the standard search at 128/60, use `--standard` without stream options.

Use a representative sample on an idle GPU. A stream is a queue of work
inside one CUDA process. Batches on separate streams use the same receptor
maps but have their own pose buffers. More streams can hide time spent
moving data, until the GPU, host or file system becomes the limiting factor.

**Automatic selection and benchmarking.** A docking command chooses a search and schedule without timing alternatives. To benchmark, run `shoal autotune` separately with the same inputs and a fresh report path.

```sh
shoal autotune --backend cuda --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --report auto.json
```

For an [eligible CUDA library](throughput.md#prepare-a-full-screen), the tuner enables warp reduction and selects the [throughput pilot](#tune-the-throughput-search) if the sample fills at least one candidate layout (16 ligands with the default grid). Keep all caps within 2–64. Requesting worker counts or disabling stream tuning selects standard tuning. A small sample can also change the selected search. Check `--throughput` or `--standard` on the CUDA recommendation before reusing it. `--tune-streams` requires a stream pilot and leaves the search choice open.

## Run a pilot

The example and worker comparisons in this section use the **standard
search**. If you plan to use `--throughput`, [tune that search separately](#tune-the-throughput-search).

Follow the [stream setup](../README.md#maximize-gpu-throughput)
first. Keep the receptor, box, library, GPU, seed and search settings the same
as in production. This example requires working stream support.

```sh
shoal autotune --standard --tune-streams --backend cuda --warp-reduce --device 0 --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --sample-size 2048 --report tuning.json
```

Without `--tune-streams`, the tuner detects eligible CUDA screens and uses
the same stream grid. It falls back to conventional workers for other jobs
and explains why a CUDA job couldn't use streams. A normal docking command
doesn't run a pilot or load an earlier report.

| Goal | Options to add to the pilot |
| --- | --- |
| Try one process with 1–20 streams and batch caps 16, 32 and 64 | None |
| Test a narrower range | `--stream-counts 2 3 4 --batch-sizes 32 64` |
| Compare streams with conventional workers | `--worker-counts 1 2 4` |
| Compare conventional workers only | Replace `--tune-streams` with `--no-tune-streams` |

`--stream-counts` requires streaming. `--batch-sizes` controls both paths
when comparing them. The conventional-only defaults are 1, 4, 7, 10 and 12
workers at caps of 8, 16 and 32. Stream trials always use one process.

## How Shoal picks a configuration

For a standard pilot, Shoal follows these steps.

1. Shoal samples up to `--sample-size` distinct ligand files (default 2,048 for streams and 1,024 for workers).
   Stream tuning needs at least 64 files for the reference. Configurations
   without a full batch per stream or worker are skipped. Use at least 1,280
   ligands for the full stream grid (20 × 64).
2. After warm-up, a stream pilot runs a conventional reference with
   `--workers 1 --batch 64 --streams 0`. Every successful trial, including
   confirmations, must reproduce its score CSV and all PDBQT files byte for
   byte. A mismatch stops tuning without a recommendation.
3. The tuner measures the other configurations in randomized order. It
   repeats the two fastest successful ones twice each and recommends the
   highest median throughput across three trials. The JSON report records
   times, settings and verification counts. A failed trial has a `null`
   time and cannot win.

Timing covers dispatch, worker setup, ligand loading, docking and pose
output. Stream pilots also time the score CSV. Argument parsing, sample
selection and byte comparisons are outside the timer. The tuner discards
temporary outputs and never changes the scoring function or search budget.

## Use the result

Copy the recommended flags into your full screening command. For example,
a standard recommendation with `--workers 1 --batch 32 --streams 7` gives

```sh
shoal --standard --backend cuda --warp-reduce --device 0 --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --workers 1 --batch 32 --streams 7 --out-dir docked
```

Keep the original search settings, device and seed. A winner with
`--streams 0` uses conventional workers. If rates are close, compare the
leading settings on a larger sample before committing a long screen.
Retune after changing the GPU, host, storage, input distribution, backend,
software version, starts or steps. Reuse the flags on equivalent machines.

## Tune the throughput search

Use a representative directory of prepared ligands and the same receptor,
box, device and seed you intend to use for the full screen. The
[two-ligand example](throughput.md#try-the-two-example-ligands) is too small
for a useful pilot. To fill 20 streams at cap 64, supply at least 1,280
distinct files. Use a new JSON report path. To require throughput during tuning, specify `--throughput --warp-reduce`. The tuner supplies the stream counts.

```sh
shoal autotune --throughput --backend cuda --device 0 --warp-reduce --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --seed 42 --sample-size 2048 --report throughput.json
```

This pilot tests **only streamed configurations of the throughput search**.
Each trial uses one worker and temporary checkpointed output. The default
grid covers 1–20 streams and caps of 16, 32 and 64. Shoal skips layouts
that cannot fill one batch per stream from the sample.

The first successful timed layout supplies the reference. Each later trial
must reproduce the ordered ligand list, exact scores and pose bytes. The
tuner follows `pose_path` because the part directory can vary. A mismatch
stops tuning. The pilot never switches to conventional workers.
The tuner repeats the three fastest successful layouts twice, first in reverse
order and then in forward order. It chooses the best median throughput
across all three trials for each layout. The JSON report identifies the search
with `search.throughput` and records the reference under `verification`.

To narrow the grid, add `--stream-counts 1 2 3 4 --batch-sizes 16 32`.
Omit `--worker-counts` and `--no-tune-streams`. The pilot takes candidate
lists. Use a single positive `--streams` value and a single `--batch` value
when you launch the full screen.

The RTX 4090 example used eight streams and a batch cap of 64. Use the
stream count and batch cap recommended for your own workload. Keep `--throughput` on the production
command. Shoal does not automatically load the JSON report.

```sh
shoal --throughput --backend cuda --device 0 --warp-reduce --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --seed 42 --workers 1 --streams 8 --batch 64 --out-dir production-screen
```

Use a new output directory for the full run. To [resume an interrupted
screen](throughput.md#resume-after-an-interruption), keep its original
layout and add `--resume` to the screening command. A pilot has no
production checkpoint to resume.
