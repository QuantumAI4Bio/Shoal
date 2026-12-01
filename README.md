# Shoal

Shoal docks flexible ligands into a receptor binding site on a GPU. It searches many candidate poses in parallel, refines promising poses, and reuses receptor maps across ligand batches. Selected receptor side chains can move during docking. OpenCL is the default backend. An [experimental CUDA backend](#experimental-cuda-backend) is available for NVIDIA GPUs.

## Install

Download a bundle from [GitHub Releases](https://github.com/QuantumAI4Bio/Shoal/releases/latest) and extract the entire archive. The bundle includes the executable, its libraries, and the prepared examples. Open a terminal in the extracted `shoal/` directory and keep `_internal/` beside the executable.

| Platform | Bundle | GPU requirements | Verification |
| --- | --- | --- | --- |
| Windows x86-64 | `shoal-windows-x86_64.zip` | Vendor GPU driver with OpenCL | Docking tested on RTX 4090 and Intel UHD 770 |
| Linux x86-64 | `shoal-linux-x86_64.tar.gz` | glibc 2.35 or newer and a GPU OpenCL ICD | CI build and CLI checks |
| macOS Apple Silicon | `shoal-macos-arm64.tar.gz` | Apple OpenCL GPU | CI build and CLI checks |
| macOS Intel | `shoal-macos-x86_64.tar.gz` | Apple OpenCL GPU | CI build and CLI checks |

### Run your first docking job

On Windows PowerShell, run these commands in the extracted folder.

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

The example writes `1iep_docked.pdbqt`. On a supported NVIDIA GPU, Windows and Linux x86-64 bundles can also [run with CUDA](#experimental-cuda-backend). The commands below use `shoal`. Substitute `.\shoal.exe` or `./shoal` when running directly from the bundle, or add the executable's directory to your `PATH`.

### GPU setup and troubleshooting

If `--list-devices` reports no OpenCL GPU, check the GPU driver and its OpenCL runtime. On Linux, your GPU vendor's runtime must register an OpenCL ICD. The macOS bundle uses Apple's OpenCL framework through its bundled bridge. For a Mac source installation, use the conda-forge environment described in [Build from source](#build-from-source). The non-Windows bundles still need GPU docking verification on target hardware. See the [PyOpenCL driver guide](https://documen.tician.de/pyopencl/misc.html).

Use `--device 0` or a unique substring such as `--device 4090` to select a listed GPU. Shoal normally prefers a discrete GPU. On a GPU with limited memory, try the included [batch walkthrough](examples/README.md#batch-screening-and-score-csv) with `--workers 1 --batch 4` for a single OpenCL context and a smaller batch.

## Dock one ligand

Shoal takes prepared PDBQT files. The walkthroughs work from the extracted bundle or the repository root.

- [Rigid-receptor docking with 1IEP](examples/README.md#rigid-receptor-docking-with-1iep) redocks imatinib into ABL kinase.
- [Flexible-receptor docking with 1FPU](examples/README.md#flexible-receptor-docking-with-1fpu) docks imatinib while allowing the Thr315 side chain to move.
- [Batch screening and score CSV](examples/README.md#batch-screening-and-score-csv) screens two prepared ligands and shows how to inspect the results.

A Vina-style box file specifies `center_x`, `center_y`, `center_z` and `size_x`, `size_y`, `size_z` in Å. You can also pass `--center X Y Z --size X Y Z`. Each output PDBQT contains ranked models and their docking scores.

For your own run, prepare receptors and ligands with [Meeko](https://meeko.readthedocs.io/) or an equivalent PDBQT preparation tool.

## Screen a ligand library

Use a directory containing prepared ligand PDBQTs, one molecule per file. Request one output mode when you only need the top pose for each compound.

```sh
shoal --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --out-dir docked --num-modes 1
```

For a specific ligand list, replace `--ligand-dir ligands` with `--ligand-index ligands.txt`. Put one PDBQT path on each line. Relative paths resolve from the directory containing the index. Blank lines and lines starting with `#` are ignored. You can also give several paths after `--ligand`. Shoal checks every supplied input path before docking.

Library runs default to `./docked/` and write one `<ligand>_out.pdbqt` file per input. Use unique ligand basenames and keep the input and output folders separate. If any destination already exists, the run stops before docking. Choose a new directory for a new run, or explicitly pass `--overwrite` to replace results at those paths.

Open `scores.csv` in the output directory for one row per input in input order. Use `--summary PATH` for a different CSV location or to request one for a single-ligand run. The CSV records the ligand path, the score of its top-ranked pose, the planned pose path, a status, any error, and CNNscore when available. Failed rows have blank scores, and the CLI exits nonzero if any ligand fails. Successful pose files are still available. To rank Vina results, filter for `status=ok` and sort `best_score` from lowest to highest.

### Default settings and GPU workers

| Option | Default | What it controls |
| --- | ---: | --- |
| `--scoring` | Vina | Scoring function for search and refinement. |
| `--starts` | 2,048 | Initial candidate poses per ligand. Increase for a broader search. |
| `--steps` | 60 | Relaxation iterations in each search round. |
| `--rounds` | 3 | Reseeding rounds after the initial search. |
| `--finalists` | 48 | Candidate poses retained for reseeding and final refinement. |
| `--refine-steps` | 54 | Iterations in the final pose refinement. |
| `--num-modes` | 9 | Maximum number of poses written per ligand. |
| `--seed` | 42 | Random seed for the pose search. |
| `--workers` | 7 | Maximum concurrent Shoal processes on the selected GPU. |
| `--batch` | 16 | Maximum ligands per worker’s batched GPU launch. |

Each worker receives a **disjoint** set of ligands and creates its own GPU context. Shoal starts at most one worker per full batch. Single-ligand runs stay in one process. Set `--workers 1` to use one GPU context. If a GPU has limited memory, try fewer workers or a smaller batch cap.

With multiple workers, Shoal automatically shares one read-only copy of the receptor maps on compatible NVIDIA GPUs on Windows and Linux. Windows requires the OpenCL external-memory extensions and a CUDA 12.8 or newer driver interface. Linux requires external-memory file descriptor support. On macOS and other configurations, workers use private maps. Use `--no-share-receptor-maps` to request private maps or `--share-receptor-maps` to require sharing in a multi-worker run.

The default uses fixed refinement. `--staged` gives every candidate a short initial pass and continues selected candidates. `--auto-stage` chooses between fixed and staged refinement from the search budget and the effective first GPU batch in each worker. `--warp-reduce` enables NVIDIA-specific energy reduction. These search options can change the poses found. Starts and steps control different parts of search and have no numerical equivalence to Vina’s exhaustiveness.

The fastest measured screening setting on the RTX 4090 used 512 starts and 60 steps with NVIDIA warp reduction. Use this setting for a faster first pass. Increase the search budget when re-docking selected hits.

```sh
shoal --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --out-dir docked --num-modes 1 --workers 7 --batch 16 --starts 512 --steps 60 --auto-stage --warp-reduce
```

Use `shoal --help` for the full option list and [RTX 4090 verification](#rtx-4090-verification) for throughput across search budgets.

### Tune GPU batch settings (optional)

Run `shoal autotune` to find the fastest tested worker count and batch size for a large screen. The pilot takes the receptor, box, and a representative ligand library or index. It uses OpenCL by default and accepts `--backend cuda`. Installation and ordinary docking use the regular defaults.

```sh
shoal autotune --receptor receptor.pdbqt --config box.txt --ligand-dir ligands \
  --starts 2048 --steps 60 --num-modes 1 --report tuning.json
```

The tuner tests combinations of worker counts and batch sizes on the same sample of up to 1,024 ligands. It repeats the two fastest configurations and prints the recommended `--workers` and `--batch` values based on completed ligands per second. Timings include worker startup, so use a larger `--sample-size` if startup dominates a pilot for a long screen. Pilot poses are written to temporary directories. The optional JSON report records the backend, search settings, and trial timings alongside the recommendation. Use `shoal autotune --help` to see all calibration options.

**Rerun the tuner whenever you change `--starts`, `--steps`, or the backend.** Use the same search, scoring, and output settings as the production screen. Run both with fixed refinement or both with `--staged` so the search stays consistent across batch sizes. Rerun for a different GPU or VM shape, or when the receptor or ligand library changes substantially.

For GCP Batch, run the pilot once on a representative VM for each GPU and VM configuration. Copy the printed `--workers` and `--batch` values into the ordinary Shoal docking command in that job's configuration. All tasks and Spot replacements can reuse those flags. Assign one Shoal command to each GPU and let Shoal distribute that task's ligand shard across its own workers.

## Experimental CUDA backend

On Windows or Linux x86-64 with an NVIDIA driver compatible with CUDA 12.9,
run `install-cuda` once from the extracted release bundle. This downloads
the official CUDA Python and NVRTC wheels into a `cuda-runtime/` folder next
to the executable. Keep this folder with the executable and `_internal/`
when moving the bundle. Setup needs internet access and write access to the
extracted folder. The resulting executable can run offline with the NVIDIA
driver. The bundle supplies its own Python and obtains the runtime compiler
during setup.

On Windows PowerShell:

```powershell
.\shoal.exe install-cuda
.\shoal.exe --backend cuda --list-devices
.\shoal.exe --backend cuda --warp-reduce --receptor examples/1iep/receptor.pdbqt --ligand examples/1iep/ligand.pdbqt --config examples/1iep/box.txt --out 1iep_cuda.pdbqt
```

On Linux:

```sh
./shoal install-cuda
./shoal --backend cuda --list-devices
./shoal --backend cuda --warp-reduce --receptor examples/1iep/receptor.pdbqt --ligand examples/1iep/ligand.pdbqt --config examples/1iep/box.txt --out 1iep_cuda.pdbqt
```

For a Python source installation, use the `cuda` extra. Substitute the
executable for `python -m shoal` in the examples below when using a bundle.

```sh
python -m pip install -e ".[cuda]"
python -m shoal --backend cuda --list-devices
python -m shoal --backend cuda --warp-reduce --receptor examples/1iep/receptor.pdbqt --ligand examples/1iep/ligand.pdbqt --config examples/1iep/box.txt --out 1iep_cuda.pdbqt
```

For a ligand library, select the backend and search budget in the screening
command:

```sh
python -m shoal --backend cuda --warp-reduce --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --out-dir docked-cuda --num-modes 1 --workers 7 --batch 16 --starts 512 --steps 60
```

To [tune the CUDA worker count and batch size](#tune-gpu-batch-settings-optional)
for that screen, use the same backend and search settings in the pilot:

```sh
python -m shoal autotune --backend cuda --warp-reduce --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --starts 512 --steps 60 --num-modes 1 --report tuning-cuda.json
```

Copy the recommended `--workers` and `--batch` values to the CUDA docking command.

Use `--backend opencl` to select OpenCL explicitly. CUDA compiles and caches
its kernels on first use and gives each worker private receptor maps.
Both backends use the same search settings and scoring options. Repeated runs
with the same backend and seed reproduced the tested output files byte for
byte, and the two backends can find different final poses.

On a Windows RTX 4090, CUDA processed **463 ligands/s** versus **316 ligands/s**
for OpenCL in a 10,000-ligand ZINC screen against 2BM2. Both runs used
512 starts, 60 steps, seven workers, a batch cap of 16, and private receptor
maps. Rates are medians of three runs including startup and pose output.
The [benchmark script](scripts/benchmark_cuda.py) runs paired trials on your
prepared ligands and records timing, GPU utilization, memory, and score
differences. Choose a new output directory for each benchmark.

```sh
python scripts/benchmark_cuda.py --ligands ligands --receptor receptor.pdbqt --config box.txt --count 10000 --device 4090 --output cuda-comparison
```

## Choose a scoring function

`--scoring` selects the function used for pose search and refinement. Use the same scoring function when comparing scores across compounds.

| Value | Scoring function | Inputs |
| --- | --- | --- |
| `vina` | AutoDock Vina. This is the default. | Receptor PDBQT and box |
| `vinardo` | Vinardo | Receptor PDBQT and box |
| `ad4` | AutoDock4 | AutoGrid4 maps |
| `dkoes_scoring` | smina’s dkoes preset with charge-dependent solvation | Receptor PDBQT and box |
| `dkoes_fast` | smina’s faster dkoes preset | Receptor PDBQT and box |

```sh
shoal --scoring vinardo --receptor receptor.pdbqt --config box.txt --ligand ligand.pdbqt --out vinardo_out.pdbqt
shoal --scoring ad4 --maps receptor --ligand ligand.pdbqt --out ad4_out.pdbqt
```

For `ad4`, pass the prefix of the affinity, electrostatic, and desolvation map files. In the example these include `receptor.C.map`, `receptor.e.map`, and `receptor.d.map`. The maps specify the box and grid spacing. Include maps for all atom types used in the run.

Vina weights can be overridden with `--vina-weights GAUSS1 GAUSS2 REPULSION HYDROPHOBIC HBOND`. The CLI also supports optional GNINA reranking after a Shoal search. Install [GNINA](https://github.com/gnina/gnina) separately. Add `--gnina-rescore` for the executable on `PATH` or `--gnina-rescore /path/to/gnina`. Set `--gnina-model MODEL` to choose a model and supply `--gnina-receptor PATH` when starting from AutoGrid maps. GNINA ranks retained poses by CNNscore. Shoal still generates and optimizes them with `--scoring`.

See the [smina scoring presets](https://github.com/mwojcikowski/smina/blob/master/src/lib/builtinscoring.cpp) and [AutoDock Vina scoring guide](https://autodock-vina.readthedocs.io/en/latest/docking_basic.html).

## Dock with flexible receptor side chains

The [runnable 1FPU walkthrough](examples/README.md#flexible-receptor-docking-with-1fpu) includes the prepared ligand, split receptor, and search box.

Choose the side chains during receptor preparation. Generate a rigid receptor PDBQT and a matching flexible-residue PDBQT with `BEGIN_RES` and `END_RES` records and torsion branches. Keep the two atom sets disjoint. Shoal keeps the backbone and side-chain anchors fixed while it optimizes the selected side-chain torsions alongside ligand translation, orientation, and torsions.

For example, Meeko can mark chain A residue 315 as flexible in a protonated receptor PDB.

```sh
mk_prepare_receptor.py -i receptorH.pdb -o receptor -p -v --box_center 15.190 53.903 16.917 --box_size 20 20 20 -f A:315
shoal --receptor receptor_rigid.pdbqt --flex receptor_flex.pdbqt --config receptor.box.txt --ligand ligand.pdbqt --out flex_out.pdbqt
```

Use the box and residue IDs appropriate for your receptor. Every output model includes the ligand pose and matching side-chain coordinates. All five search scoring functions support flexible side chains. For AutoDock4, generate maps from the rigid part alone and supply `--scoring ad4 --maps PREFIX --flex receptor_flex.pdbqt`. GNINA can rerank flexible poses using each pose’s own receptor conformation. The engine accepts up to 128 atoms and 32 torsions per ligand, and up to 256 atoms and 96 torsions across the ligand and moving side chains combined. See the [split-receptor preparation walkthrough](https://autodock-vina.readthedocs.io/en/latest/docking_flexible.html).

## Build from source

Use Python 3.10 or newer. Release builds use Python 3.12. Clone the source, then install and run the Python CLI on Windows or Linux.

```sh
git clone https://github.com/QuantumAI4Bio/Shoal.git
cd Shoal
python -m pip install .
python -m shoal --list-devices
```

Build bundles natively for each OS and architecture. On Windows and Linux, activate a Python virtual environment and run the following.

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

To run the tests, install `pytest` and run `python -m pytest -q`. GPU-dependent tests skip when no OpenCL GPU is present.

The [developer guide](https://github.com/QuantumAI4Bio/Shoal/blob/main/docs/development.md) explains the source layout, worker scheduling, kernel structure, and Python API.

## RTX 4090 verification

Each RTX 4090 run screened the same 10,000 prepared ZINC ligands against 2BM2 with Vina scoring and wrote one pose file per ligand. Time covers launch through the last output, following a kernel-cache warm-up. GPU utilization is the mean of one-second NVIDIA samples during the steady portion of the run. Peak memory is sampled total device usage including driver and other device allocations. Throughput depends on the search budget, ligands, receptor, GPU, and system.

| Search settings | Wall time | Ligands/s | GPU utilization | Peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| **Default, 2,048 starts / 60 steps** | 62.88 s | **159** | 94% | 2,755 MiB |
| **Fastest measured, 512 starts / 60 steps with NVIDIA warp reduction** | 34.37 s | **291** | 92% | 2,659 MiB |
| NVIDIA, 1,024 starts / 60 steps | 42.76 s | 234 | 95% | 2,687 MiB |
| NVIDIA, 1,024 starts / 120 steps | 59.67 s | 168 | 96% | 2,681 MiB |
| NVIDIA, 2,048 starts / 60 steps | 61.22 s | 163 | 96% | 2,749 MiB |
| v0.1.0 default, 2,048 starts / 120 steps | 86.76 s | 115 | 97% | 2,759 MiB |

All runs used seven workers, 16 ligands per batch, one output mode, and NVIDIA driver 610.88 on Windows. The default settings use fixed refinement and portable reduction. The NVIDIA runs enabled warp reduction and automatic staging, which selected fixed refinement at these budgets. The first two rows are the v0.1.1 verification runs. The other rows are from v0.1.0, which also reached 315 ligands/s in an earlier 512/60 run.

## License

Shoal is licensed under the [GNU General Public License, version 2](LICENSE). The example fixtures and the Apple OpenCL bridge include separate third-party license notices.
