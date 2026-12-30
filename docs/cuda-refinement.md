# Streamed CUDA refinement

## Standard streamed search

Use `--standard --warp-reduce` with a positive `--streams` count to keep the standard search. Omitting `--throughput` still allows [automatic throughput selection](throughput.md#prepare-a-full-screen).

For a rigid Vina library, one CUDA process can keep several batches in flight. The command below uses a fixed search with 512 starting poses, 60 updates per grid pass, three reseeding rounds, 48 finalists and 54 final updates. The CUDA kernels still evaluate every intraligand interaction at each step. They use the standard Vina weights, pose selection and final scoring rules.

- **Prepare the receptor once.** CUDA infers rigid receptor types and builds ordered lists of nearby atoms. Oversized receptors and crowded neighbor lists fall back to the host parser. Five-point tiles index atoms for grid construction. Four-point tiles pack coordinates and contact parameters together for direct refinement. The second list costs additional device memory.
- **Balance work across poses.** For ligands that fit the 32-atom, eight-torsion kernel, a block processes eight poses of the same ligand. Grouping atoms with similar neighbor counts reduces time spent waiting for the busiest lanes. The kernel preserves each atom’s peer order and puts energies back in the original slots before summing them.
- **Specialize the grid pass.** The small kernel reuses torsion axes and pivots across updates. The 48-atom, 12-torsion kernel also has a dedicated 60-step entry point. Only complete blocks enter these kernels. Partial blocks and direct refinement use the general entry point for the corresponding shape.
- **Overlap file access and computation.** The CLI prefetches a bounded window of prepared ligands, groups them by kernel shape across read boundaries and sends output to background writers. It checks the inputs before using prefetched data and writes the CSV in input order.

The dedicated kernels activate for the 512/60 streamed CLI configuration on NVIDIA devices of compute capability 7.0 or newer. Specifying `SHOAL_CUDA_POSES_PER_BLOCK` explicitly selects the standard kernels. The larger 128-atom kernel always uses the standard receptor index lists. OpenCL, flexible-receptor docking and other scoring functions use their usual search paths.

## What throughput changes

Automatic and explicit throughput keep the default Vina weights and the selected starts/steps budget. Throughput
changes how Shoal explores and refines poses. At the same seed, the two
searches can choose different top poses. Compare pose recovery or enrichment
on a representative set before choosing a search for your library.

- **Reseeding.** In each round, throughput generates `starts / 4` mutations and `starts / 16` fresh starts. At 512/60, both searches start with 512 poses. Each of three rounds
  keeps up to 48 parents and introduces 32 fresh poses. The standard search
  makes 256 perturbed copies per round. Throughput mode makes 128. For each
  copy, it samples six parents with replacement and perturbs the best-ranked
  of the six. Translation and rotation perturbations get smaller each round.
- **Grid refinement.** In the specialized kernel for up to 32 atoms and
  eight torsions, full blocks refresh the intraligand gradient at step zero,
  every fourth step and at the end of the grid pass. Intermediate updates
  combine the current receptor-grid gradient with the most recent
  intraligand gradient. The generic grid path still refreshes at every step.
- **Final refinement.** The small-ligand kernel evaluates direct receptor
  contacts and intraligand interactions at steps 0, 6, …, 48 and 50–54.
  Other updates use the grid gradient and the last intraligand contribution.
  Only a full evaluation can replace the best pose seen during the pass.
  Larger kernels retain full evaluations throughout.

The throughput CLI also checkpoints completed batches and writes individual
PDBQT files under `part-*` directories. See [running and resuming a
screen](throughput.md) for the required options. When testing scheduling
changes, compare results **within the same search**.

## Reproduce a comparison

For a standard-search comparison, [set up CUDA](../README.md#1-set-up-cuda) for each installation and use the same prepared ligand directory, receptor, box and CUDA device. The v1.3.0 Windows and Linux x86-64 bundles include the stream helper. Replace `python -m shoal` below with `.\shoal.exe` on Windows or `./shoal` on Linux when using a bundle. Five streams is an example for testing. Run the [tuner](stream-tuning.md) to choose a stream count for your workload.

```sh
python -m shoal --standard --backend cuda --device 0 --warp-reduce --workers 1 --streams 5 --batch 64 --starts 512 --steps 60 --num-modes 1 --seed 42 --receptor receptor.pdbqt --config box.txt --ligand-dir ligands --out-dir poses
```

Warm the compilation cache once per build, then time each fresh command through process exit on an idle GPU. Use separate working directories with identical relative output paths and the same absolute inputs so the CSV path fields agree. Start each trial with a fresh output directory. Compare the full set of output filenames, every PDBQT and the score CSV outside the timer. Throughput is the number of successful ligand entries divided by elapsed seconds. Report the median of repeated runs and record the launch settings and hardware. Preparing the ligand library from SMILES is separate.

Run `python -m pytest tests/test_stream_refinement.py tests/test_stream_cli.py` to exercise block dispatch, host input grouping, receptor preparation and output parity. The GPU tests require the CUDA dependencies, native helper and a supported NVIDIA device.
