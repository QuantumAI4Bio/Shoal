---
name: shoal-throughput
description: Tune Shoal molecular docking on a user's NVIDIA GPU at 512 starts and 60 steps. Use for high-throughput CUDA setup, ligand directory indexing, benchmarking 1–20 streams (lanes) and batch sizes, or preparing a verified large-library screening command.
---

# Tune Shoal for high-throughput screening

Find the fastest **verified** schedule on the user's machine for a rigid receptor, default Vina scoring and one pose per prepared ligand. Keep the search fixed at **512 starts × 60 steps**. Optimize completed ligands per second through pose output. The setting with the most streams or highest GPU utilization need not win.

If the user wants instructions only, give them a plan without running the pilot. For a benchmark, use one Shoal process per GPU. A lane here means a CUDA stream, a queue of batches within that process. Streams share receptor grids. Increasing the stream count overlaps work but also increases memory use.

## 1. Check the machine and the job

- Locate the user's Shoal installation, prepared receptor PDBQT, Vina box configuration, ligand directory, output location and GPU. If needed, ask for missing inputs together. Use the real receptor and box for tuning.
- The commands below use `shoal` as a placeholder. Use the **same executable** throughout, including for tuning. Use `.\shoal.exe` in a Windows bundle, `./shoal` in a Linux bundle or `python -m shoal` in the source environment. Substitute the actual device and quoted paths for all examples.
- Run `shoal --version`, `shoal --backend cuda --list-devices` and `shoal autotune --help`. Select the ID printed by Shoal. Use `nvidia-smi` to check load, free memory and competing jobs. Use an idle GPU for comparisons and leave other users' jobs alone.
- This recipe targets Shoal 1.3.0 on Windows or Linux x86-64 with an NVIDIA GPU. For a bundle missing the CUDA runtime, use `shoal install-cuda` from the extracted bundle if installation is authorized. For source builds, use a Python 3.10+ environment, run `python -m pip install -e ".[cuda]"` and `python scripts/build_cuda_host.py` from the repository root. Check device discovery again. See the [CUDA setup guide](https://github.com/QuantumAI4Bio/Shoal#1-set-up-cuda) for driver and compiler requirements.
- Require `--throughput` explicitly. This search changes refinement and reseeding. Check ranking or pose quality for the intended application separately. If CUDA streams are unavailable, or the user needs flexibility, custom scoring or multiple poses, explain the incompatibility. Do not silently change the search, drop requested outputs or benchmark standard mode as a substitute.

## 2. Set up inputs, storage and caching

1. Use a flat directory with one distinct ligand per `.pdbqt` file. Keep the receptor, outputs and tuning report outside it. Shoal reads only the top level. Check the box center and size along all three axes. This path accepts up to 128 atoms and 32 torsions per ligand. Flag unsupported inputs instead of silently filtering them. Use a separate small directory for a smoke test if needed.
2. **Use `--ligand-dir` for both tuning and screening.** Shoal automatically writes an index of sorted filenames under `~/.cache/shoal/ligands/`. It checks membership on each run and reuses a valid index. This cache contains neither conformations nor poses. There is no separate indexing command. If the cache is read-only, Shoal can proceed uncached. When confirming performance, check that the same directory index is reused on the next run.
3. If the user supplies a list, preserve its membership in a separate flat directory with unique filenames, then use that directory. Check for duplicates and filename collisions before staging. Explain that directory order is sorted. A manual `--ligand-index` or individual `--ligand` arguments are incompatible with this fast path.
4. Prefer fast local input and persistent output storage with room for the checkpoint and one pose per ligand. Use local NTFS on Windows or a Linux filesystem with hard links and SQLite WAL support. The tuner writes disposable outputs to the system temporary directory. Point the child process's temporary directory at comparable storage when practical (`TEMP` and `TMP` on Windows, `TMPDIR` on Linux). Keep `SHOAL_INDEX_CACHE` and `SHOAL_CUDA_CACHE` on writable local storage and reuse them between runs. Leave `SHOAL_CUDA_POSES_PER_BLOCK` unset.
5. Preserve the default three reseeding rounds, 48 finalists, 54 final refinement steps, batch sorting and kernel shape selection. Use fixed refinement. Omit staging, shared-worker options and rescoring. Keep the same nonnegative seed throughout (42 below).

## 3. Measure all 60 schedules

Use a representative library. The tuner draws up to 2,048 distinct files using the seed. At least **1,280** files are needed to fill 20 streams at a batch cap of 64. With 16 to 1,279 files, the tuner skips layouts that cannot fill one batch per stream. Report the reduced coverage as provisional. Below 16 files, ask for a larger pilot library. Do not pad the set with duplicates. For a quick installation check, see the [two-ligand example](https://github.com/QuantumAI4Bio/Shoal/blob/main/docs/throughput.md#try-the-two-example-ligands).

Run the following as **one command** with a fresh report filename in an existing directory. Keep the explicit list to cover every stream count from 1 through 20, including odd counts. Let the tuner schedule trials on this GPU without other concurrent screens.

```sh
shoal autotune --throughput --backend cuda --device 0 --warp-reduce --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --scoring vina --seed 42 --sample-size 2048 --stream-counts 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 --batch-sizes 16 32 64 --report throughput.json
```

Use candidate lists only in the tuner. Do not pass `--worker-counts`, `--streams`, `--batch`, `--standard` or `--resume` to this pilot. It warms up, measures eligible layouts and retests the three fastest successful layouts twice. A full sweep at 2,048 ligands takes 66 timed trials, or 135,168 ligand evaluations, plus warm-up. For a short one-off screen, explain the tuning cost before recommending this full sweep.

## 4. Read the evidence

- Require a successful exit and a fresh report. Verify `backend == "cuda"`, the GPU, `sample_size` and `search` (throughput and warp reduction enabled, Vina, 512 starts, 60 steps, one mode).
- Compare `trials` with the requested grid. Each layout has `workers`, `streams`, `batch` and a list of `wall_seconds`. Distinguish skipped layouts from failed trials (`null`). Record any memory limits. Do not count failures as zero time.
- Check `verification`. The first successful timed layout is the reference. Subsequent successful trials must match ligand order, scores and pose bytes. Pose subdirectories may vary. A mismatch invalidates the pilot. Resolve the error before recommending a layout.
- Read `recommendation`. Require one worker, a positive stream count and three successful timings for the winner. Confirm its `ligands_per_second` equals the sample size divided by its median wall time. The tuner times dispatch through writing scores and poses. It excludes sample selection and verification. Avoid quoting a single fastest trial as sustained throughput.

## 5. Confirm and hand off the command

Use a fresh output path for every independent run. Replace `STREAMS` and `BATCH` with the winning integers. Shoal does **not** load the JSON automatically.

```sh
shoal --throughput --backend cuda --device 0 --warp-reduce --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --scoring vina --seed 42 --workers 1 --streams STREAMS --batch BATCH --out-dir screen
```

When benchmarking is requested, confirm the winner and a close runner-up on the same larger representative subset if available (for example, 10,000 ligands). Keep the sample order and input paths identical between trials. Use fresh output paths and alternate the two layouts for three trials each on one idle GPU. Time the full command from launch through exit, including file I/O. Keep cached and cold timings distinct.

Open `<out-dir>/scores.csv` after a successful exit. Check for one `status=ok` row per input, a finite `best_score` and a nonempty PDBQT at each `pose_path`. Resolve relative pose paths from the launch directory. Match by ligand across layouts and compare scores and pose bytes. Investigate discrepancies before recommending a change.

Report the median end-to-end rate, range, successful count and failures separately from the pilot rate. Rank fully verified layouts by median completed ligands per second on this larger sample. If the order changes, show both results and use the larger run for the final command. If the difference is within run-to-run variation, report a tie and favor lower measured memory use.

Return the GPU, Shoal version, sample size, number of tested and failed layouts, report path, selected flags and a copyable command with all paths and values filled in. Explain any limits on verification. If the user asked only for tuning, stop before the production screen.

## 6. Keep long screens reproducible

- Submit the whole assigned directory in one invocation. Use the default checkpoint writer and `scores.csv`. Start with an output directory that does not exist. Keep the entire directory, including `.shoal/`, after interruptions. Resume with the same build, inputs, settings and paths by adding `--resume`. Never edit unstarted ligands or retune an in-progress screen.
- On multiple GPUs, tune once per equivalent GPU, CPU and storage configuration. Give each GPU disjoint inputs, its own device ID and its own output path. Retune after changing hardware, host allocation, filesystem, library mix, receptor, box, version or search budget. Provision paid resources only if requested.
