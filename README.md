# Shoal

Shoal docks prepared small molecules into protein binding sites on a GPU. It supports single-ligand docking, library screening, and flexible receptor side chains. The default scoring function is Vina. Shoal uses OpenCL by default and supports [experimental CUDA docking](#experimental-cuda-backend) on NVIDIA GPUs.

[Read the preprint](https://arxiv.org/abs/2612.07960) · [How to cite Shoal](#citation)

![Animation of the Shoal docking workflow, from receptor interaction grids to ranked ligand poses](docs/media/shoal.gif)

[Download the original MP4](docs/media/shoal.mp4?raw=true)

## Install

Download a precompiled bundle from the [latest release](https://github.com/QuantumAI4Bio/Shoal/releases/latest). Version 0.1.3 fixes flexible-pose coordinate export when the ligand and flexible receptor residues have more than 32 torsions combined. It also includes batch autotuning and optional CUDA support on Windows and Linux x86-64.

| Platform | Release archive |
| --- | --- |
| Windows x86-64 | `shoal-windows-x86_64.zip` |
| Linux x86-64 | `shoal-linux-x86_64.tar.gz` |
| macOS Apple Silicon | `shoal-macos-arm64.tar.gz` |
| macOS Intel | `shoal-macos-x86_64.tar.gz` |

Extract the entire archive and open a terminal in the extracted `shoal/` directory. Keep `_internal/` beside the executable. OpenCL docking on Windows and Linux needs a GPU driver with OpenCL support. The Linux bundles require glibc 2.35 or newer. OpenCL docking on Linux also needs a vendor OpenCL ICD. The macOS bundles use Apple's OpenCL framework.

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

Use a directory containing prepared ligand PDBQTs, one molecule per file. Request one output mode when you only need the top pose for each compound.

```sh
shoal --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --out-dir docked --num-modes 1
```

For a specific ligand list, replace `--ligand-dir ligands` with `--ligand-index ligands.txt`. Put one PDBQT path on each line. Relative paths resolve from the directory containing the index. Blank lines and lines starting with `#` are ignored. You can also give several paths after `--ligand`. Shoal checks every supplied input path before docking.

Library runs default to `./docked/` and write one `<ligand>_out.pdbqt` file per input. Use unique ligand basenames and keep the input and output folders separate. If any destination already exists, the run stops before docking. Choose a new directory for a new run, or explicitly pass `--overwrite` to replace results at those paths.

Open `scores.csv` in the output directory for one row per input in input order. Use `--summary PATH` for a different CSV location or to request one for a single-ligand run. The CSV records the ligand path, the score of its top-ranked pose, the planned pose path, a status, any error, and CNNscore when available. Failed rows have blank scores, and the CLI exits nonzero if any ligand fails. Successful pose files are still available. To rank Vina results, filter for `status=ok` and sort `best_score` from lowest to highest.

### Maximum-throughput screening on NVIDIA GPUs

For high-throughput library screening, select [CUDA](#experimental-cuda-backend)
with `--backend cuda`, use `--starts 512 --steps 60`, and run **multiple
workers on the same GPU**. Start with four workers and a batch cap of 16
ligands per worker:

```sh
shoal --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --out-dir docked-cuda --num-modes 1 --backend cuda --warp-reduce --starts 512 --steps 60 --workers 4 --batch 16
```

This configuration processed a median of 467 ligands per second on one
RTX 4090 in a 10,000-ligand screen against 2BM2. Use the
[autotuner](#tune-gpu-batch-settings-optional) with the same backend and
search settings to choose worker and batch values for your GPU and
library. The 512-start setting uses a smaller search budget than the
default 2,048 starts. Check it on representative ligands before a full screen.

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
| `--batch` | 16 | Maximum number of ligands grouped into one batch per worker. |

Each worker receives a **disjoint** set of ligands and creates its own GPU context. Shoal starts at most one worker per full batch. Single-ligand runs stay in one process. Set `--workers 1` to use one GPU context. If a GPU has limited memory, try fewer workers or a smaller batch cap.

On the current `main` branch, OpenCL workers automatically share read-only receptor maps on compatible NVIDIA GPUs on Windows and Linux. Other configurations, including CUDA, give each worker its own maps. With OpenCL on `main`, use `--no-share-receptor-maps` for private maps or `--share-receptor-maps` to require sharing.

The default uses fixed refinement. `--staged` gives every candidate a short initial pass and continues selected candidates. `--auto-stage` chooses between fixed and staged refinement from the search budget and the effective first GPU batch in each worker. `--warp-reduce` enables NVIDIA-specific energy reduction. These search options can change the poses found. Starts and steps control different parts of search and have no numerical equivalence to Vina’s exhaustiveness.

Run `shoal --help` for the full option list.

### Tune GPU batch settings (optional)

With the current source or a v0.1.3 or newer bundle, run `shoal autotune` to compare worker counts and batch sizes on a representative ligand sample. Use the same GPU, backend, receptor, and search settings you plan to use for screening.

```sh
shoal autotune --receptor receptor.pdbqt --config box.txt --ligand-dir ligands \
  --backend cuda --warp-reduce --starts 512 --steps 60 --num-modes 1 --report tuning.json
```

By default, the tuner samples up to 1,024 ligands and retests the two fastest configurations. Copy its recommended `--workers` and `--batch` values into your screening command. Use a larger `--sample-size` if worker startup dominates the timing. The optional JSON report records the settings and trial timings. Run `shoal autotune --help` for the full list of options.

**Rerun the tuner whenever you change `--starts`, `--steps`, or the backend.** Use the same search, scoring, and output settings as the production screen. Run both with fixed refinement or both with `--staged` so the search stays consistent across batch sizes. Rerun for a different GPU or VM shape, or when the receptor or ligand library changes substantially.

For cloud batch jobs, tune once per GPU model and VM configuration. Assign one Shoal command per GPU and reuse the selected flags across equivalent tasks and Spot replacements.

## Experimental CUDA backend

CUDA is available in v0.1.3 and newer on Windows and Linux x86-64 with an NVIDIA
driver compatible with CUDA 12.9.

- **Python installation.** Run `python -m pip install ".[cuda]"` from the repository root in an activated environment.
- **Executable bundle.** Use a [v0.1.3 or newer release bundle](https://github.com/QuantumAI4Bio/Shoal/releases/latest) or [build one from source](#build-from-source) with CPython 3.12. Then run `.\shoal.exe install-cuda` on Windows or `./shoal install-cuda` on Linux from the extracted bundle. This one-time setup downloads the CUDA dependencies to `cuda-runtime/`. Keep that directory and `_internal/` with the executable when moving the bundle.

Check the GPU, then run the prepared example:

```sh
shoal --backend cuda --list-devices
shoal --backend cuda --warp-reduce --receptor examples/1iep/receptor.pdbqt --ligand examples/1iep/ligand.pdbqt --config examples/1iep/box.txt --out 1iep_cuda.pdbqt
```

For library screening, add `--backend cuda --warp-reduce` to the
screening command. Pass the same flags to [the autotuner](#tune-gpu-batch-settings-optional)
to select worker and batch settings for CUDA. CUDA compiles and caches
its kernels on first use. Backend selection can change the poses and scores
found at the same seed.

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

The [developer guide](docs/development.md) covers the source layout, GPU kernels, and Python API.

## Reproduce the paper's backend benchmark

The paired OpenCL and CUDA screen used one RTX 4090, 10,000 prepared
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
