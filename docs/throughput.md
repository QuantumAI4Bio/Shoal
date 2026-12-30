# Checkpoint a CUDA screen

An eligible [CUDA library screen](../README.md#quick-start-for-cuda-screening) selects throughput automatically. Look for `Automatically selected --throughput` even with `--quiet`. The search can change poses and scores even at the same seed. Use `--standard` to preserve the [standard search](cuda-refinement.md) with or without streams. Only throughput supports `--resume`.

## Set up Shoal

For 128 starts and 60 steps, use [v1.3.0](https://github.com/QuantumAI4Bio/Shoal/releases/tag/v1.3.0) or later. Throughput at 1,024 starts and 60 steps requires v1.2.0 or later. Finish existing screens with the version you used to start them.
Use Windows or Linux x86-64 with an NVIDIA driver compatible with CUDA 12.9.
The examples use GPU 0. Check your device number before you start.

### Precompiled bundle

Extract the entire archive. In the extracted `shoal/` directory, run the
setup command once, then check the device list. The bundle includes the
native helper. You can skip the source build.

| Platform | Install CUDA dependencies | Check devices | Use in place of `shoal` below |
| --- | --- | --- | --- |
| Windows PowerShell | `.\shoal.exe install-cuda` | `.\shoal.exe --backend cuda --list-devices` | `.\shoal.exe` |
| Linux | `./shoal install-cuda` | `./shoal --backend cuda --list-devices` | `./shoal` |

### Build from source

Use this checkout or extract the v1.3.0 source archive. In the directory containing `pyproject.toml`,
activate a Python 3.10+ virtual environment. Use MSVC x64 and the Windows SDK
on Windows, or g++ 11 or newer and the [OpenCL loader](linux-streams.md#build-and-check-the-cpu-host)
on Linux. The helper builds without `nvcc`.

```sh
python -m pip install -e ".[cuda]"
python scripts/build_cuda_host.py
python -m shoal --version
python -m shoal --backend cuda --list-devices
```

Use `shoal` or `python -m shoal` in the activated environment.

## Try the two example ligands

Create a new input directory containing only the two prepared ligand files.
Leave the receptor in `examples/1iep/`.

**Windows PowerShell**

```powershell
New-Item -ItemType Directory -Path demo-ligands
Copy-Item -LiteralPath examples/1iep/ligand.pdbqt, examples/p69.pdbqt -Destination demo-ligands
```

**Linux**

```sh
mkdir demo-ligands
cp examples/1iep/ligand.pdbqt examples/p69.pdbqt demo-ligands/
```

Start a fresh screen. Shoal creates `demo-screen/`. This small example checks
the workflow. Use a representative library for [stream tuning](stream-tuning.md#tune-the-throughput-search).

```sh
shoal --throughput --backend cuda --device 0 --warp-reduce --receptor examples/1iep/receptor.pdbqt --config examples/1iep/box.txt --ligand-dir demo-ligands --starts 512 --steps 60 --num-modes 1 --seed 42 --workers 1 --streams 1 --batch 16 --out-dir demo-screen
```

After a successful exit, open `demo-screen/scores.csv`. Look for two rows
with `status=ok`. Each `pose_path` points to one individual `<ligand>_out.pdbqt`
in `part-00/` through `part-09/`. Some parts may be empty. Use the CSV to
locate poses in input order, even when batches finish out of order. Sort
successful rows by `best_score` from lowest to highest to rank the ligands.

## Prepare a full screen

| Setting | Required for throughput mode |
| --- | --- |
| Receptor and scoring | Rigid receptor, box and default Vina weights. Omit flexible side chains, custom weights, AutoGrid maps and GNINA rescoring. |
| Search | `--num-modes 1`, fixed refinement, three reseeding rounds, 48 finalists and 54 final steps. Keep batch sorting and kernel shape selection enabled. |
| Device | `--backend cuda` on Windows or Linux x86-64 with the native stream helper. Use warp reduction, one worker, 1â€“20 streams, a batch cap of 2â€“64 and a nonnegative seed. |
| Ligands | One prepared ligand per `.pdbqt` file directly inside `--ligand-dir`. Use unique filenames and keep the receptor outside the library. |
| Output | A new `--out-dir` for each independent run. Keep the default `scores.csv`. Omit `--out`, `--summary` and `--overwrite`. |

Keep the defaults for `--rounds 3 --finalists 48 --refine-steps 54`.
Leave `--staged`, `--auto-stage` and `--share-receptor-maps` off.
Leave `SHOAL_CUDA_POSES_PER_BLOCK` unset. Use `--ligand-dir` alone without `--ligand` or `--ligand-index`.

**Automatic selection.** Use a [budget enabled for automatic selection](../README.md#quick-start-for-cuda-screening). Omit `--streams` to let Shoal enable `--warp-reduce` and default to one worker and a batch cap of 32. It uses three streams unless starts are at least 8,192 or starts multiplied by the cap exceeds 65,536. Either condition selects one stream. This rule runs no benchmark.

**Choose a layout.** With an explicit positive `--streams` count, supply `--warp-reduce`. The defaults become one worker and a cap of 64. Shoal still checks automatic eligibility. Use `--streams 0` for conventional workers. Ineligible requests follow standard validation, so an incompatible stream request can fail. New throughput runs stop if the output directory already exists, even if it is empty. Choose a fresh path, or resume an existing checkpoint with the same options.

**Require throughput.** The demo uses `--throughput` to require this search at 128/60, 256/60, 512/60, 1024/60, 2048/60, 2048/120 or 8192/120 (starts/steps). Provide `--warp-reduce` and a positive `--streams` count. Incompatible options fail before screening. Keep standard runs in separate directories. Even `--standard --overwrite` cannot take over a throughput checkpoint.

Shoal supports up to 128 atoms and 32 torsions per ligand. Each formatted
output pose must fit the checkpoint limit of 140,000 bytes. Long PDBQT
remarks count toward that limit.

### Directory indexing and filenames

Supply `--ligand-dir` alone for both the pilot and the full run. Shoal
indexes all top-level `.pdbqt` files in sorted order. Spaces, additional
dots and non-ASCII characters are allowed, as in `series A.03.pdbqt`
and `ligand-Î².pdbqt`. Give each file a name before `.pdbqt`. Avoid names
that collide on your filesystem and reserved Windows filenames. Quote any
command-line path containing spaces. Use the standard search for a manual
`--ligand-index` or individual `--ligand` arguments.

**Keep every ligand file unchanged until the screen is complete, including
ligands that have yet to run.** The [directory cache](../README.md#3-point-shoal-at-your-ligand-directory)
stores sorted filenames. Shoal records the ordered input paths at startup
without a separate pass over the ligand contents. It saves a ligand's
content hash when its batch commits. If an unstarted ligand changes in
place, `--resume` cannot detect the edit. For a revised library, start a
new screen.

## Resume after an interruption

Use a persistent local disk with SQLite write-ahead logging support and
enough space for both the checkpoint and the individual pose files. On Windows,
use local NTFS storage. On Linux, the filesystem must support hard links. Only one process can own an
output directory at a time. For multiple GPUs, give each command a separate
input shard and output directory.

Shoal saves each batch's scores and complete pose bytes in
`<out-dir>/.shoal/results.sqlite`. When several batches are already waiting
for disk access, up to four can share a transaction. An isolated batch
can commit immediately. Shoal reports `Committed` and queues individual
PDBQT files only after the transaction succeeds. If interrupted, `--resume`
can repeat uncommitted work and restore missing files from committed batches.
Keep the entire directory, including any SQLite journal files. Shoal writes
`scores.csv` after the pose writers finish.

Once the previous process has stopped, use the original working directory and
repeat the command with only `--resume` added. For the example above, run
this command **only if you interrupted the screen**.

```sh
shoal --throughput --backend cuda --device 0 --warp-reduce --receptor examples/1iep/receptor.pdbqt --config examples/1iep/box.txt --ligand-dir demo-ligands --starts 512 --steps 60 --num-modes 1 --seed 42 --workers 1 --streams 1 --batch 16 --out-dir demo-screen --resume
```

- Resume requires an existing checkpoint. Keep the same build, device,
  stream count, batch cap and output layout. Do not retune mid-screen.
- Shoal checks the ordered input paths, receptor and configuration file
  contents, search settings and the contents of **every committed ligand**.
  You must keep uncommitted ligand files unchanged because Shoal cannot
  verify their original contents.
- Shoal restores missing committed poses and docks only the remaining
  ligands. An interrupted batch that never committed can run again.
- On Windows, a forced stop can leave empty pose files. Before the final
  score table exists, Shoal checks each such path against its committed
  batch, saves the empty files in a new folder under `.shoal/` and restores
  the poses from the checkpoint. A nonempty conflicting file is never
  replaced. Resume a 1.0.0 screen with that same build. If it reports a
  conflict, keep a backup of the output directory and move only the reported
  zero-byte pose files outside it before retrying.
- Recovery stops on unexpected or conflicting pose files or a conflicting
  `scores.csv`. Check the original inputs and command. To change the search,
  library or layout, start in a new output directory without `--resume`.

See [how the searches differ](cuda-refinement.md#what-throughput-changes)
before comparing pose recovery or screening quality across modes.
