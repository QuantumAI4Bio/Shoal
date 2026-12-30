# Shoal

Shoal docks prepared small molecules into protein binding sites on a GPU. It supports single-ligand docking, library screening, and flexible receptor side chains. The default scoring function is Vina. Shoal uses OpenCL by default and supports [experimental CUDA docking](#experimental-cuda-backend) on NVIDIA GPUs.

[First docking job](#run-your-first-docking-job) · [Screen a library](#screen-a-ligand-library) · [Save the top poses](#save-the-top-poses) · [Maximize GPU throughput](#maximize-gpu-throughput) · [Resume a CUDA screen](#checkpoint-a-cuda-screen) · [Scoring functions](#choose-a-scoring-function) · [Flexible docking](#dock-with-flexible-receptor-side-chains)

## Quick start for CUDA screening

**Working with a coding agent?** Point it to the [Shoal throughput skill](.agents/skills/shoal-throughput/SKILL.md) to tune a 512-start, 60-step CUDA screen on your GPU. [Copy an example prompt](#tune-with-an-agent).

[Install the bundle or set up the source version](#1-set-up-cuda) on Windows or Linux x86-64. For a precompiled bundle, replace `shoal` with `.\shoal.exe` in Windows PowerShell or `./shoal` on Linux. From source, use `shoal` or `python -m shoal`. New to docking? [Try one bundled ligand first](#run-your-first-docking-job).

**Fast CUDA screening.** The library examples use the high-throughput search for one pose per ligand. You do not need a speed flag for an eligible command. The single-ligand, OpenCL, flexible-receptor and multi-pose examples use standard search.

Put one prepared ligand PDBQT per file in a flat `ligands/` directory. Keep the rigid receptor outside it. Choose a new output directory that does not yet exist.

```sh
shoal --backend cuda --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --out-dir screen
```

Check for `Automatically selected --throughput`. After a successful run, `screen/scores.csv` lists one row per ligand. Follow `pose_path` to its top-ranked PDBQT file. To continue an interrupted throughput run, repeat the command with `--resume` and keep the inputs unchanged.

| Goal | How to run |
| --- | --- |
| Fast screen, one pose per ligand | Use the command above. Shoal selects throughput automatically for eligible CUDA directory screens. |
| Require the fast path | Add `--throughput --warp-reduce --streams 3`. Shoal will reject incompatible settings. Replace 3 with your [tuned stream count](#4-find-the-best-stream-count-and-batch-size). |
| Return to standard search | Add `--standard` to the automatic command. If you specified `--throughput`, replace it with `--standard`. Use a fresh output directory and omit `--resume`. |
| Save up to X ranked poses | Use `--standard --num-modes X` without stream or resume options. [See the five-pose example](#save-the-top-poses). |

**Automatic selection.** Use `--backend cuda`, `--ligand-dir`, `--num-modes 1` and a fresh `--out-dir` with a rigid receptor and default Vina scoring. Supported starts/steps pairs in this source tree are **128/60, 256/60, 512/60, 1024/60, 2048/60, 2048/120 and 8192/120**. Keep fixed refinement with three rounds, 48 finalists and 54 final steps. Shoal supplies warp reduction, one worker, a batch cap of 32 and [one or three streams](docs/throughput.md#prepare-a-full-screen). The native helper is included in Windows and Linux x86-64 bundles. Other valid searches use standard mode. Running without explicit backend and pose options defaults to OpenCL and up to nine poses.

**128 starts and 60 steps.** Starting with v1.3.0, eligible screens and `shoal autotune` use throughput automatically at `--starts 128 --steps 60`. Use the same budget for tuning and screening. To require throughput explicitly, add `--throughput --warp-reduce` and, for docking, the tuned `--streams` count. To reproduce the earlier search at 128/60, use `--standard` and omit `--streams`.

Throughput at 1,024 starts and 60 steps requires v1.2.0 or later. At 1,024 starts and 120 steps, use standard search without streams.

At 512/60 both searches start with 512 poses and take 60 steps per grid pass. In each of the next three rounds, throughput refines 128 perturbed poses instead of 256. It favors higher-ranked parents and reuses some gradient calculations for small ligands. Both searches use the same Vina scoring formula, but can return different poses and scores at the same seed. Check recovery or enrichment on your target. To reproduce the standard search, add `--standard` and keep the original settings. See [conventional and streamed controls](#maximize-gpu-throughput).

**Before a large screen, tune on a sample.** Automatic mode chooses a search policy and a starting layout without benchmarking your GPU. Run the [stream and batch pilot](#4-find-the-best-stream-count-and-batch-size) first. Use the same hardware and search settings as the production run, with a representative ligand directory and a fresh report path.

```sh
shoal autotune --backend cuda --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --report throughput.json
```

Check the search on the `Recommended:` line. Copy its flags into a new screen with a fresh output path. See [how the pilot selects a layout](docs/stream-tuning.md#tune-the-throughput-search).

[Read the preprint](https://arxiv.org/abs/2612.07960) · [How to cite Shoal](#citation)

![Animation of the Shoal docking workflow, from receptor interaction grids to ranked ligand poses](docs/media/shoal.gif)

[Download the original MP4](docs/media/shoal.mp4?raw=true)

## Install

Choose a precompiled archive from [Shoal v1.3.0](https://github.com/QuantumAI4Bio/Shoal/releases/tag/v1.3.0) or [install from source](#build-from-source). All four bundles support OpenCL. The Windows and Linux x86-64 bundles include the CUDA stream helper and tuner. **Bundle users can skip compilation.** For CUDA, [run `install-cuda` once](#1-set-up-cuda).

| Platform | Release archive |
| --- | --- |
| Windows x86-64 | `shoal-windows-x86_64.zip` |
| Linux x86-64 | `shoal-linux-x86_64.tar.gz` |
| macOS Apple Silicon | `shoal-macos-arm64.tar.gz` |
| macOS Intel | `shoal-macos-x86_64.tar.gz` |

Extract the entire archive and open a terminal in the extracted `shoal/` directory. Keep `_internal/` beside the executable. OpenCL docking on Windows and Linux needs a GPU driver with OpenCL support. The Linux bundles require glibc 2.35 or newer. OpenCL docking on Linux also needs a vendor OpenCL ICD. The macOS bundles use Apple's OpenCL framework.

### Run your first docking job

From source, run the Linux commands below with `python -m shoal` in place of `./shoal`. For a Windows bundle, run these commands in PowerShell from the extracted folder.

```powershell
.\shoal.exe --version
.\shoal.exe --list-devices
.\shoal.exe --receptor examples/1iep/receptor.pdbqt --ligand examples/1iep/ligand.pdbqt --config examples/1iep/box.txt --out 1iep_docked.pdbqt
```

On Linux or macOS, use the executable in the extracted folder.

```sh
./shoal --version
./shoal --list-devices
./shoal --receptor examples/1iep/receptor.pdbqt --ligand examples/1iep/ligand.pdbqt --config examples/1iep/box.txt --out 1iep_docked.pdbqt
```

The example redocks imatinib and writes ranked poses to `1iep_docked.pdbqt`. The commands below use `shoal`. From a bundle, use `.\shoal.exe` on Windows or `./shoal` on Linux and macOS. From a Python installation, `python -m shoal` also works.

### GPU setup and troubleshooting

If `--list-devices` reports no OpenCL GPU, check the GPU driver and its OpenCL runtime. On Linux, the vendor runtime must register an OpenCL ICD. See the [PyOpenCL driver guide](https://documen.tician.de/pyopencl/misc.html).

Use `--device 0` or a unique substring such as `--device 4090` to select a listed GPU. Shoal normally prefers a discrete GPU. On a GPU with limited memory, try the included [batch walkthrough](examples/README.md#batch-screening-and-score-csv) with `--workers 1 --batch 4` for a single OpenCL context and a smaller batch.

## Prepare your inputs

For Vina docking, provide a receptor PDBQT, a ligand PDBQT, and a search box that covers the binding site. The walkthroughs work from the extracted bundle or the repository root.

- [Rigid-receptor docking with 1IEP](examples/README.md#rigid-receptor-docking-with-1iep) redocks imatinib into ABL kinase.
- [Flexible-receptor docking with 1FPU](examples/README.md#flexible-receptor-docking-with-1fpu) docks imatinib while allowing the Thr315 side chain to move.
- [Batch screening and score CSV](examples/README.md#batch-screening-and-score-csv) screens two prepared ligands and shows how to inspect the results.

A Vina-style box file specifies `center_x`, `center_y`, `center_z` and `size_x`, `size_y`, `size_z` in Å. You can also pass `--center X Y Z --size X Y Z`. Each output PDBQT contains ranked models and their docking scores.

For your own run, prepare receptors and ligands with [Meeko](https://meeko.readthedocs.io/) or an equivalent PDBQT preparation tool.

## Screen a ligand library

For fast CUDA screening, put one prepared ligand per `.pdbqt` file directly in `ligands/`. Keep the receptor outside this folder. Only the top level is scanned.

```sh
shoal --backend cuda --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --out-dir docked
```

**Standard example for all platforms.** The bundled list selects two ligands. Run the following from the repository or extracted bundle root and check `example-screen/scores.csv` for two rows with `status=ok`.

```sh
shoal --standard --receptor examples/1iep/receptor.pdbqt --config examples/1iep/box.txt --ligand-index examples/screen.txt --out-dir example-screen --num-modes 1
```

**Shoal indexes `--ligand-dir` automatically** for docking and autotuning. It caches the sorted filenames and checks the directory on each run, so adding, removing or renaming a ligand updates the list. Shoal always reads the current PDBQT files. The cache contains no molecular data, scores or poses.

For a subset, a custom order or files in several folders, use `--standard` and replace `--ligand-dir ligands` with `--ligand-index ligands.txt`. Put one PDBQT path on each line. Relative paths resolve from the directory containing the index. Blank lines and lines starting with `#` are ignored. You can also give several paths after `--ligand`. Shoal checks every supplied input path before docking.

Standard library runs default to `./docked/` and write one `<ligand>_out.pdbqt` file per input. Use unique ligand basenames and keep the input and output folders separate. If any destination already exists, the run stops before docking. Choose a new directory for a new run, or explicitly pass `--overwrite` to replace results at those paths.

Open `scores.csv` in the output directory for one row per input in input order. Use `--summary PATH` for a different CSV location or to request one for a single-ligand run. The CSV records the ligand path, the score of its top-ranked pose, the planned pose path, a status, any error, and CNNscore when available. Failed rows have blank scores, and the CLI exits nonzero if any ligand fails. Successful pose files are still available. To rank Vina results, filter for `status=ok` and sort `best_score` from lowest to highest.

### Save the top poses

Use `--num-modes X` to save up to X distinct poses for each ligand. Here is a complete CUDA example using the two bundled ligands.

```sh
shoal --standard --backend cuda --receptor examples/1iep/receptor.pdbqt --config examples/1iep/box.txt --ligand examples/1iep/ligand.pdbqt examples/p69.pdbqt --starts 512 --steps 60 --num-modes 5 --out-dir top5
```

For your library, replace `--ligand examples/1iep/ligand.pdbqt examples/p69.pdbqt` with `--ligand-dir ligands`. For OpenCL, replace `--backend cuda` with `--backend opencl`.

- Each successful ligand gets **one PDBQT file**. Open that file to see the ranked poses in separate `MODEL` blocks. The score for each pose appears in its `REMARK VINA RESULT` line. The CSV reports only the best score per ligand.
- The default maximum is 9. Choose a value from 1 through `--finalists` (48 by default). Similar poses are clustered, so fewer than X distinct poses may be available.
- Throughput mode and CUDA streams support **one output pose**. To save several poses, use standard mode and omit `--throughput`, `--streams` and `--resume`. Changing the search can change rank one.

## Maximize GPU throughput

For the highest screening throughput on NVIDIA, use CUDA with one output pose and tune the schedule on your own library. The steps below use the high-throughput search. [Standard mode](#save-the-top-poses) is available when you need multiple poses or want to reproduce the original search.

Start with **one CUDA process per GPU** and tune how many batches it runs at once. Each CUDA stream is a queue that processes batches of ligands. While one stream is moving data, another can run computations. Streams share one copy of the receptor grids. The best stream count depends on the GPU, the molecules and how quickly the host can read and write files. If you already have CUDA and a ligand directory, jump to [the tuner](#4-find-the-best-stream-count-and-batch-size).

### Tune with an agent

The [Shoal throughput skill](.agents/skills/shoal-throughput/SKILL.md) is a standalone Markdown file. Give it to Claude or any other agent that can read files and run local commands. If you use a precompiled bundle, attach the file or share its link and tell the agent where to find the Shoal executable.

> Read `.agents/skills/shoal-throughput/SKILL.md` or the attached skill file. Tune GPU 0 using `receptor.pdbqt`, `box.txt` and my `ligands/` directory. Use CUDA high-throughput mode with 512 starts, 60 steps and one pose per ligand. Test 1–20 streams, verify the fastest settings and give me the full command. Stop before production.

The skill uses `--throughput` and the automatic directory index. It sweeps **1–20 CUDA streams** in one process at batch caps of **16, 32 and 64**. Supply at least 1,280 distinct ligands to cover all 60 combinations. The agent checks the timing report and verifies scores and pose files before recommending a command. To tune manually, follow the steps below.

### 1. Set up CUDA

Use an NVIDIA driver compatible with CUDA 12.9 on Windows or Linux x86-64. Select the GPU number printed by `shoal --backend cuda --list-devices`. The examples below use device 0.

**Precompiled v1.3.0 bundle.** Open a terminal in the extracted `shoal/` directory and run the commands for your platform. The first command downloads the CUDA runtime into `cuda-runtime/`. Use `.\shoal.exe` on Windows or `./shoal` on Linux wherever the examples below use `shoal`.

| Platform | One-time setup | Check the GPU |
| --- | --- | --- |
| Windows PowerShell | `.\shoal.exe install-cuda` | `.\shoal.exe --backend cuda --list-devices` |
| Linux | `./shoal install-cuda` | `./shoal --backend cuda --list-devices` |

**Source installation.** Use this checkout or extract the [v1.3.0 source archive](https://github.com/QuantumAI4Bio/Shoal/releases/tag/v1.3.0). Open the root directory and activate a Python 3.10+ virtual environment. For streams, use MSVC x64 with the Windows SDK or g++ 11 or newer. See the [Linux walkthrough](docs/linux-streams.md) for system packages.

```sh
python -m pip install -e ".[cuda]"
python scripts/build_cuda_host.py
python -m shoal --version
python -m shoal --backend cuda --list-devices
```

### 2. Choose the search budget

For a fast first pass, try **512 starts, 60 steps and one output pose** with the default Vina scoring function. This searches fewer starting poses than the default of 2,048. Check pose recovery or enrichment on a representative set for your target before screening the full library. Keep this budget fixed while tuning the GPU.

Use a rigid receptor, default Vina weights and fixed refinement. Leave rounds, finalists, final refinement, sorting and shape specialization at their defaults. The [quick start](#quick-start-for-cuda-screening) lists every supported budget.

### 3. Point Shoal at your ligand directory

Use `--ligand-dir ligands` in both commands below. The first run creates the index. Subsequent runs reuse it as long as the filenames match. Shoal checks file types while listing the directory and resolves the output folder once for the whole screen.

Throughput requires a ligand directory. An automatically cached directory index works with this mode. A user-supplied `--ligand-index` file requires standard search.

Shoal stores indexes under `~/.cache/shoal/ligands/`. Set `SHOAL_INDEX_CACHE` to choose another directory, for example on local storage on a compute node. If the cache is unavailable, Shoal still screens the library. You can safely delete the cache between runs.

For a custom order, switch to `--standard` and replace `--ligand-dir ligands` with `--ligand-index ligands.txt`. Regenerate the list whenever the library changes.

<details>
<summary>Create a manual ligand list</summary>

**Windows PowerShell**

```powershell
$files = Get-ChildItem -LiteralPath .\ligands -File -Filter '*.pdbqt' | Sort-Object Name | Select-Object -ExpandProperty FullName
[System.IO.File]::WriteAllLines((Join-Path $PWD 'ligands.txt'), [string[]]$files)
```

**Linux**

```sh
find "$PWD/ligands" -maxdepth 1 -type f -name '*.pdbqt' | LC_ALL=C sort > ligands.txt
```

</details>

### 4. Find the best stream count and batch size

Before submitting a large library, run this pilot once on an idle GPU of the type you will use. Use your actual receptor and box, a representative mixture of small and large ligands, and the same storage as the full job. Keep the search settings fixed. The pilot below samples up to 2,048 ligands. Supply at least 1,280 prepared ligands so every combination can fill its first set of batches.

```sh
shoal autotune --throughput --backend cuda --device 0 --warp-reduce --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --sample-size 2048 --report tuning.json
```

The tuner tests **1–20 streams** at batch caps of **16, 32 and 64**. Enough ligands must be available to fill a layout. Shoal checks scores and pose files against the first successful layout, retimes the three fastest layouts twice and recommends the highest median throughput. More streams require more GPU memory. The tuner runs only when requested.

Open `tuning.json` to compare the measured wall times under `trials` and inspect `recommendation`. Test the winning layout on a larger, representative subset before committing the full library. Check the number of successful rows in `scores.csv` and time the whole command through file output. If another layout is just as fast and uses less memory, choose that one.

For a cluster or cloud batch, tune once per GPU type and VM configuration. Pass the chosen flags to each matching machine and give each GPU a different subset and output directory. Repeat the pilot when the GPU, CPU allocation, storage, receptor, ligand mix, Shoal version, or search settings change. In particular, retune after changing `--starts` or `--steps`.

### 5. Screen the library

Read the `Recommended:` line and use its search mode, worker count, stream count and batch cap. The CLI does not load `tuning.json` automatically. For example, if the pilot recommends one worker, three streams and a batch cap of 64, the full command is

```sh
shoal --throughput --backend cuda --device 0 --warp-reduce --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --workers 1 --batch 64 --streams 3 --out-dir docked-cuda
```

For a standard control, replace `--throughput` with `--standard` and choose a different output directory. For conventional execution, omit `--streams` as well. If you change the search mode, repeat tuning in that mode.

For implementation details and a reproducible comparison, see [CUDA refinement](docs/cuda-refinement.md).

### Checkpoint a CUDA screen

Automatic throughput and explicit `--throughput` use the same checkpoint format. To require that search and reject incompatible settings, specify `--throughput --warp-reduce` and a positive stream count. Use [the supported budgets and settings](docs/throughput.md#prepare-a-full-screen).

[Set up CUDA](#1-set-up-cuda) with the v1.3.0 bundle or source installation. Put prepared ligand PDBQTs directly in `ligands/` and keep the receptor outside it. From the bundle or source root, try the included 1IEP receptor and a fresh output directory.

```sh
shoal --throughput --backend cuda --device 0 --warp-reduce --receptor examples/1iep/receptor.pdbqt --config examples/1iep/box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --seed 42 --workers 1 --streams 8 --batch 64 --out-dir screen-1iep
```

Eight streams is an example. For a full library, [tune with `shoal autotune --throughput`](docs/stream-tuning.md#tune-the-throughput-search) first. Use the recommended positive stream count and batch cap in the screening command.

Shoal saves each completed batch as soon as the checkpoint writer is available. When several batches are already waiting, up to four share one durable disk write. Each batch keeps a separate recovery record. The progress counter advances only after the transaction commits. Finish or resume screens started with an older build using that same build before upgrading.

**Keep all inputs unchanged, even ligands that have yet to run.** If interrupted, keep the entire output directory, including `.shoal/`, and rerun the same command with `--resume` appended. Shoal verifies the ordered paths, receptor, configuration, search settings and contents of committed ligands. It cannot detect edits to unstarted ligands at the same paths.

Resume with the same Shoal build that started the screen. On Windows, Shoal recovers empty pose files left by a forced stop before the final score table is written. See the [recovery guide](docs/throughput.md#resume-after-an-interruption) for screens started under v1.0.0.

On completion, open `screen-1iep/scores.csv` and follow each `pose_path` to the individual PDBQT in a `part-*` subdirectory. See the [two-ligand example, input requirements and recovery instructions](docs/throughput.md).

### Practical tips for large screens

- **Confirm the recommendation.** Time the top configurations on a larger sample with the same output settings. Compare completed ligands per second and check `scores.csv` for failures. If two settings perform similarly, choose the one that uses less memory.
- **Keep the GPU fed.** Run one library command per receptor instead of launching Shoal per ligand. Use fast local storage for inputs and poses when possible. A single process can reuse its receptor grids across all batches.
- **Scale across GPUs.** Split the library into disjoint subsets. For `--throughput`, put each subset in a separate ligand directory. Run one command per GPU with its own `--device`, inputs and output directory. Reuse a pilot on equivalent machines.
- **Retune when the workload changes.** Repeat the pilot after changing starts, steps, scoring, output modes, refinement, backend or Shoal version, or after substantial changes to the GPU, host, storage, receptor or library.
- **Using a flexible receptor, another scoring function or multiple output poses?** Omit `--throughput`, `--resume` and `--streams` and tune conventional workers with your actual search options. The same approach works with OpenCL.

## Default settings and GPU workers

| Option | Default | What it controls |
| --- | ---: | --- |
| `--scoring` | Vina | Scoring function for search and refinement. |
| `--starts` | 2,048 | Initial candidate poses per ligand. Increase for a broader search. |
| `--steps` | 60 | Relaxation iterations in each search round. |
| `--rounds` | 3 | Reseeding rounds after the initial search. |
| `--finalists` | 48 | Candidate poses retained for reseeding and final refinement. |
| `--refine-steps` | 54 | Iterations in the final pose refinement. |
| `--num-modes` | 9 | [Maximum ranked poses per ligand](#save-the-top-poses). Set to 1 for throughput mode. |
| `--seed` | 42 | Random seed for the pose search. |
| `--workers` | 7 | Maximum processes per GPU for conventional runs. Streaming uses one. |
| `--streams` | Automatic if eligible, otherwise 0 | Set 1–20 with `--warp-reduce` to overlap batches. Zero selects conventional workers. |
| `--batch` | 16 conventional | Automatic throughput defaults to 32 with streams omitted. Explicit positive stream counts default to 64. Streaming accepts 2–64. |
| `--standard` | Off | Keep the standard search with conventional workers or streams. |
| `--throughput` | Automatic if eligible | Require checkpointed throughput with an explicit stream count for docking. |
| `--resume` | Off | Continue an automatic or explicit throughput checkpoint. |

**Search effort for Vina users.** In AutoDock Vina, [`--exhaustiveness`](https://autodock-vina.readthedocs.io/en/latest/faq.html) controls search effort by setting the number of independent searches per ligand. Shoal lets you adjust search breadth and depth separately. Increase `--starts` to explore more initial poses or `--steps` to allow more refinement per pose in each round. Shoal uses promising poses to seed later rounds, so there’s no direct numerical conversion to Vina’s `--exhaustiveness`.

**Switching from QuickVina 2.1?** To aim for similar top-ranked pose recovery, start with the settings below.

| Your usual QuickVina 2.1 setting | Suggested Shoal options |
| --- | --- |
| `--exhaustiveness 1` | `--starts 128 --steps 60` |
| `--exhaustiveness 10` | `--starts 2048 --steps 120` |

These starting points use top-ranked pose recovery within 2 Å of the crystal pose on CASF-2016 and the Astex Diverse Set. At 128/60, the standard search recovered 53.8% and 54.5% respectively, and throughput recovered 52.5% and 54.9%. QuickVina at exhaustiveness 1 recovered 54.3% and 55.3%. Check recovery on representative complexes for your target before a large screen.

In conventional runs, each worker receives a **disjoint** set of ligands and creates its own GPU context. Shoal starts at most one worker per full batch. Single-ligand runs stay in one process. Set `--workers 1` to use one GPU context. If a GPU has limited memory, try fewer workers or a smaller batch cap.

OpenCL workers automatically share read-only receptor maps on compatible NVIDIA GPUs on Windows and Linux. Independent CUDA processes each have their own maps. All streams within one process share its maps. With OpenCL, use `--no-share-receptor-maps` for private maps or `--share-receptor-maps` to require sharing.

The default uses fixed refinement. `--staged` gives every candidate a short initial pass and continues selected candidates. `--auto-stage` chooses between fixed and staged refinement from the search budget and the effective first GPU batch in each worker. `--warp-reduce` enables NVIDIA-specific energy reduction. These search options can change the poses found.

Run `shoal --help` for the full option list.

### Tune GPU batch settings (optional)

For a standard rigid Vina screen, replace `--throughput` with `--standard --tune-streams` in the [CUDA stream pilot](#4-find-the-best-stream-count-and-batch-size). To shorten that pilot, add `--stream-counts 1 3 10 20`. Use a new JSON report path for each run.

For the checkpointed search, use the [throughput pilot](docs/stream-tuning.md#tune-the-throughput-search). For other workloads, run `shoal autotune` with your docking flags and `--report tuning.json` in place of the output directory. Omit `--tune-streams` to let Shoal choose an eligible pilot. Use `--no-tune-streams` to test only conventional workers. To compare conventional workers alongside an eligible stream search, add `--worker-counts 1 2 4`. See [tuning options and verification](docs/stream-tuning.md).

## Experimental CUDA backend

[Set up CUDA for the v1.3.0 bundle or source installation](#1-set-up-cuda) on Windows or Linux x86-64 with a CUDA 12.9-compatible NVIDIA driver. When moving a bundle, keep `cuda-runtime/` and `_internal/` with the executable.

Check the GPU, then run the prepared example:

```sh
shoal --backend cuda --list-devices
shoal --backend cuda --warp-reduce --receptor examples/1iep/receptor.pdbqt --ligand examples/1iep/ligand.pdbqt --config examples/1iep/box.txt --out 1iep_cuda.pdbqt
```

For standard library screening, add `--standard --backend cuda --warp-reduce` to the
screening command. Pass the same flags to [the autotuner](#4-find-the-best-stream-count-and-batch-size)
to select a schedule for your workload. CUDA compiles and caches
its kernels on first use. Backend selection can change the poses and scores
found at the same seed.

### Conventional CUDA screening

The following optimizations also work without streams for eligible searches.

- **Batch preparation.** Shoal groups ligands by GPU kernel size within a window and prepares the next window while the GPU docks the current one. This requires more than one batch per worker and a batch cap above one. Either `--auto-stage` or `--no-sort-batches` disables this grouping. The CSV still follows input order.
- **Pose selection.** For eligible fixed searches with up to 2,048 candidate poses per ligand and up to 256 finalists, CUDA ranks and selects parents on the GPU. Borderline distance comparisons can fall back to CPU-assisted selection.
- **Duplicate checks.** The distance calculation stops as soon as the partial sum proves two poses are too far apart to be duplicates.
- **Final refinement.** Larger launches can refine the default 48 finalists for each of 16 ligands together.

These changes keep the scoring function and search budget fixed. The gains depend on the workload. Use the [optional tuner](#4-find-the-best-stream-count-and-batch-size) to remeasure scheduling on your GPU after upgrading.

## Choose a scoring function

**Vina is the default** in the CLI and Python API. Omit `--scoring` or pass `--scoring vina` to use Vina in either search mode. All 13 choices are built into the Windows, Linux and macOS bundles. Use `shoal --help` to see the options in your installed version. Names are case-sensitive.

To try another function, add `--scoring NAME` to a regular docking command or pass `scoring="NAME"` to `DockingSession`. The same choices work on OpenCL and CUDA where available. Omit `--streams`, `--throughput` and `--resume` when switching scorers. CUDA streaming is specialized for rigid, single-mode Vina screens. Other scoring functions use the regular GPU docking path and can have different runtimes. Compare scores only within one scoring function.

Shoal evaluates all 13 built-in scores directly. The links point to reference implementations. You can run Shoal without installing those projects.

| Value | Scoring function | Inputs | Reference implementation |
| --- | --- | --- | --- |
| `vina` | AutoDock Vina. This is the default. | Receptor PDBQT and box | [AutoDock Vina](https://github.com/forlilab/AutoDock-Vina/blob/v1.2.7/src/lib/scoring_function.h) |
| `vinardo` | Vinardo (AutoDock Vina 1.2.7 radii and typing) | Receptor PDBQT and box | [AutoDock Vina](https://github.com/forlilab/AutoDock-Vina/blob/v1.2.7/src/lib/scoring_function.h) |
| `vinardo_smina` | smina's Vinardo variant (aromatic `A` 1.9 Å and `SA` hydrophobic, smina rotor count) | Receptor PDBQT and box | [smina](https://github.com/mwojcikowski/smina/blob/master/src/lib/builtinscoring.cpp) |
| `mvina` | mVina re-fitted Vina contact and rotor weights | Receptor PDBQT and box | [mVina](https://github.com/sontungngo/mvina) |
| `lin_f9` | Lin_F9 (8–12 Å `Gauss_61`/`Gauss_62` shell, `SA` acceptor, `Zn`/`Ca`/`Fe`/`Mn` metal bond and radii) | Receptor PDBQT and box | [Lin_F9](https://github.com/cyangNYU/Lin_F9_test) |
| `ad4` | AutoDock4 | AutoGrid4 maps | [AutoDock4](https://github.com/ccsb-scripps/AutoDock4) |
| `dkoes_scoring` | smina’s dkoes preset with charge-dependent solvation | Receptor PDBQT and box | [smina](https://github.com/mwojcikowski/smina/blob/master/src/lib/builtinscoring.cpp) |
| `dkoes_fast` | smina’s faster dkoes preset | Receptor PDBQT and box | [smina](https://github.com/mwojcikowski/smina/blob/master/src/lib/builtinscoring.cpp) |
| `vina_xb` | VinaXB directional halogen-bond (`Cl`/`Br`/`I` σ-hole) terms on top of Vina (rigid receptor) | Receptor PDBQT and box | [VinaXB](https://github.com/sirimullalab/vinaXB) |
| `vinaSH` | VinaSH directional sulfur σ-hole term on top of Vina (rigid receptor) | Receptor PDBQT and box | [VinaVerse](https://github.com/CinarogluLab/VinaVerse) |
| `vina_xbsh` | Combined VinaXB halogen-bond and VinaSH sulfur σ-hole terms on top of Vina (rigid receptor) | Receptor PDBQT and box | [VinaVerse](https://github.com/CinarogluLab/VinaVerse) |
| `vina_carb` | Vina-Carb carbohydrate CHI (φ/ψ/ω) torsional energies with BFMP ring classification | Receptor PDBQT and box | [Vina-Carb](https://github.com/GLYCAM-Web/vina_carb) |
| `glycotorch` | GlycoTorch-Vina GAG-specific CHI (φ/ψ) torsional energies with Cremer-Pople ring classification | Receptor PDBQT and box | [GlycoTorch-Vina](https://github.com/EricBoittier/GlycoTorch-Vina) |

```sh
shoal --scoring vinardo --receptor receptor.pdbqt --config box.txt --ligand ligand.pdbqt --out vinardo_out.pdbqt
shoal --scoring lin_f9 --receptor receptor.pdbqt --config box.txt --ligand ligand.pdbqt --out linf9_out.pdbqt
shoal --scoring vina_xbsh --receptor receptor.pdbqt --config box.txt --ligand ligand.pdbqt --out xbsh_out.pdbqt
shoal --scoring vina_carb --receptor receptor.pdbqt --config box.txt --ligand glycan.pdbqt --out carb_out.pdbqt
shoal --scoring ad4 --maps receptor --ligand ligand.pdbqt --out ad4_out.pdbqt
```

For `ad4`, pass the prefix of the affinity, electrostatic, and desolvation map files. In the example these include `receptor.C.map`, `receptor.e.map`, and `receptor.d.map`. The maps specify the box and grid spacing. Include maps for all atom types used in the run.

`vina_xb`, `vinaSH`, and `vina_xbsh` require a rigid receptor (they do not support `--flex`). For `vina_carb` and `glycotorch`, preserve the PDBQT atom names, residue identifiers and rotatable glycosidic bonds. Recognized linkages contribute torsion energies during candidate selection and ranking. The local gradient uses the underlying Vina terms. Ligands without recognized linkages use Vina scoring.

Vina weights can be overridden with `--vina-weights GAUSS1 GAUSS2 REPULSION HYDROPHOBIC HBOND`. The CLI also supports optional GNINA reranking after a Shoal search. Install [GNINA](https://github.com/gnina/gnina) separately. Add `--gnina-rescore` for the executable on `PATH` or `--gnina-rescore /path/to/gnina`. Set `--gnina-model MODEL` to choose a model and supply `--gnina-receptor PATH` when starting from AutoGrid maps. GNINA ranks retained poses by CNNscore. Shoal still generates and optimizes them with `--scoring`.

See the [AutoDock Vina scoring guide](https://autodock-vina.readthedocs.io/en/latest/docking_basic.html).

## Dock with flexible receptor side chains

The [runnable 1FPU walkthrough](examples/README.md#flexible-receptor-docking-with-1fpu) includes the prepared ligand, split receptor, and search box.

Choose the side chains during receptor preparation. Generate a rigid receptor PDBQT and a matching flexible-residue PDBQT with `BEGIN_RES` and `END_RES` records and torsion branches. Keep the two atom sets disjoint. Shoal keeps the backbone and side-chain anchors fixed while it optimizes the selected side-chain torsions alongside ligand translation, orientation, and torsions.

For example, Meeko can mark chain A residue 315 as flexible in a protonated receptor PDB.

```sh
mk_prepare_receptor.py -i receptorH.pdb -o receptor -p -v --box_center 15.190 53.903 16.917 --box_size 20 20 20 -f A:315
shoal --receptor receptor_rigid.pdbqt --flex receptor_flex.pdbqt --config receptor.box.txt --ligand ligand.pdbqt --out flex_out.pdbqt
```

Use the box and residue IDs appropriate for your receptor. Every output model includes the ligand pose and matching side-chain coordinates. Ten of the [13 scoring options](#choose-a-scoring-function) support flexible side chains. Only `vina_xb`, `vinaSH` and `vina_xbsh` require a rigid receptor. For AutoDock4, generate maps from the rigid part alone and supply `--scoring ad4 --maps PREFIX --flex receptor_flex.pdbqt`. GNINA can rerank flexible poses using each pose’s own receptor conformation. The engine accepts up to 128 atoms and 32 torsions per ligand, and up to 256 atoms and 96 torsions across the ligand and moving side chains combined. See the [split-receptor preparation walkthrough](https://autodock-vina.readthedocs.io/en/latest/docking_flexible.html).

## Build from source

Use this checkout or download and extract the **Source code** archive from [Shoal v1.3.0](https://github.com/QuantumAI4Bio/Shoal/releases/tag/v1.3.0). Open a terminal in the directory containing `pyproject.toml` and activate a Python 3.10+ virtual environment. Release builds use Python 3.12.

For CUDA streams or `--throughput`, follow [the source installation for CUDA](#1-set-up-cuda). For OpenCL on Windows or Linux, run the following.

```sh
python -m pip install -e .
python -m shoal --version
python -m shoal --list-devices
```

### Package an executable

Build bundles natively for each OS and architecture. On Windows and Linux x86-64, the build includes the stream helper and needs the [C++ compiler described above](#maximize-gpu-throughput). Add `--no-cuda-host` to the build command to package conventional execution only. Activate a Python virtual environment and run the following.

```sh
python -m pip install . "pyinstaller>=6.12,<7"
python scripts/build_native.py --output-root dist --archive
```

On macOS, use a native Miniforge installation for your architecture to build with the Apple OpenCL bridge.

```sh
conda create -n shoal-build -c conda-forge python=3.12 pip "pyopencl>=2024.3" ocl_icd_wrapper_apple pyinstaller
conda activate shoal-build
python -m pip install --no-deps .
python scripts/build_native.py --output-root dist --archive
```

The executable and its libraries are under `dist/<platform>/shoal/`. The archive goes in `dist/`. The build bundles Python, Shoal, and the kernel sources. Build with CPython 3.12 on Windows or Linux x86-64 to use the optional `install-cuda` command. Run `--list-devices` or `--backend cuda --list-devices` and the one-ligand example on the target machine to verify GPU execution.

To run the tests, install `pytest` and run `python -m pytest -q`. The OpenCL and CUDA tests require their respective runtimes and hardware. Install the `cuda` extra to run the CUDA selection tests.

The [developer guide](docs/development.md) covers the source layout, GPU kernels, and Python API.

## Compare conventional OpenCL and CUDA workers

This separate test of conventional workers used one RTX 4090, 10,000 prepared
ZINC ligands, and the 2BM2 receptor. Both backends used Vina scoring,
512 starts, 60 steps, seven workers, a batch cap of 16, and warp reduction.
Each worker used private receptor maps. The script runs three paired trials
by default and includes pose output in the timing.

With the [CUDA Python installation](#experimental-cuda-backend) and
`nvidia-smi` available, run the [benchmark script](scripts/benchmark_cuda.py)
from the repository root. Supply your prepared ligand directory, receptor
PDBQT, and box. Use the paper's inputs for a like-for-like reproduction,
and run a short untimed screen on each backend first to warm its kernel cache.

```sh
python scripts/benchmark_cuda.py --ligands ligands --receptor receptor.pdbqt --config box.txt --count 10000 --device 4090 --output cuda-comparison
```

The script takes the first `--count` ligand files in sorted filename order.
Choose an output directory that does not exist. Open `results.json` there
for the timings, GPU utilization, peak memory, and paired score differences.

## Citation

If you use Shoal in your research, please cite the [arXiv preprint](https://arxiv.org/abs/2612.07960).

```bibtex
@misc{nigam2026shoal,
  title        = {{Shoal}: Hundreds of docked ligands per second on a single {GPU}},
  author       = {Nigam, AkshatKumar and Setiadi, Jeffry and Gorgulla, Christoph},
  year         = {2026},
  eprint       = {2612.07960},
  archivePrefix = {arXiv},
  primaryClass = {q-bio.BM},
  url          = {https://arxiv.org/abs/2612.07960}
}
```

## License

Shoal is licensed under the [GNU General Public License, version 2](LICENSE). The example fixtures and the Apple OpenCL bridge include separate third-party license notices.
