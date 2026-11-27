# Docking examples

These examples use prepared PDBQT inputs. Run the commands from the extracted `shoal/` bundle or the repository root. Make sure `shoal --list-devices` shows your GPU. If the executable is in your current folder, replace `shoal` with `.\shoal.exe` in PowerShell or `./shoal` on Linux and macOS. A Python installation also supports `python -m shoal`. See [installation instructions](../README.md#install).

## Rigid-receptor docking with 1IEP

Redock imatinib into the ABL kinase structure [1IEP](https://www.rcsb.org/structure/1IEP).

| Input | What it contains |
| --- | --- |
| [`1iep/receptor.pdbqt`](1iep/receptor.pdbqt) | The rigid receptor. |
| [`1iep/ligand.pdbqt`](1iep/ligand.pdbqt) | Prepared imatinib with its ligand torsion tree. |
| [`1iep/box.txt`](1iep/box.txt) | The search-box center and dimensions in Å. |

```sh
shoal --receptor examples/1iep/receptor.pdbqt --ligand examples/1iep/ligand.pdbqt --config examples/1iep/box.txt --out 1iep_docked.pdbqt
```

Open `1iep_docked.pdbqt` to see the ranked ligand poses. Each `MODEL` has a `REMARK VINA RESULT` line beginning with its docking score in kcal/mol.

## Flexible-receptor docking with 1FPU

Dock the same imatinib ligand into a different ABL kinase structure, [1FPU](https://www.rcsb.org/structure/1FPU), while allowing the side chain of Thr315 in chain A to rotate.

| Input | What it contains |
| --- | --- |
| [`1fpu/receptor_rigid.pdbqt`](1fpu/receptor_rigid.pdbqt) | The receptor atoms kept fixed. |
| [`1fpu/receptor_flex.pdbqt`](1fpu/receptor_flex.pdbqt) | The Thr315 residue block and its torsion tree. |
| [`1iep/ligand.pdbqt`](1iep/ligand.pdbqt) | The same prepared imatinib ligand used above. |
| [`1fpu/box.txt`](1fpu/box.txt) | The search box for the flexible docking example. |

```sh
shoal --receptor examples/1fpu/receptor_rigid.pdbqt --flex examples/1fpu/receptor_flex.pdbqt --ligand examples/1iep/ligand.pdbqt --config examples/1fpu/box.txt --out 1fpu_flex_docked.pdbqt
```

Open `1fpu_flex_docked.pdbqt` and look for `BEGIN_RES THR A 315` inside each `MODEL`. The block gives the side-chain conformation paired with that ligand pose. To prepare a split receptor for your own run, follow the [flexible-receptor preparation instructions](../README.md#dock-with-flexible-receptor-side-chains).

## Batch screening and score CSV

The [ligand index](screen.txt) lists imatinib and P69 relative to the index file. Dock both against the 1IEP receptor to try the library workflow.

```sh
shoal --receptor examples/1iep/receptor.pdbqt --config examples/1iep/box.txt --ligand-index examples/screen.txt --out-dir demo-screen --num-modes 1
```

Open `demo-screen/scores.csv` to see the top score and pose file for each ligand. Sort the successful rows by `best_score` in ascending order to inspect the Vina ranking. This small example demonstrates file handling and score output.

## Input provenance

The prepared inputs are from the AutoDock Vina v1.2.7 tutorials. The 1IEP receptor and box are from [basic docking](https://github.com/ccsb-scripps/AutoDock-Vina/tree/8eb40404f4f45608acb3b01427587ac049f27c1f/example/basic_docking/solution). The 1FPU split receptor, box, and shared imatinib ligand are from [flexible docking](https://github.com/ccsb-scripps/AutoDock-Vina/tree/8eb40404f4f45608acb3b01427587ac049f27c1f/example/flexible_docking/solution). The accompanying [Apache 2.0 license](AutoDock-Vina-LICENSE.txt) applies to these inputs.

P69 is from the [multiple-ligand docking tutorial](https://github.com/ccsb-scripps/AutoDock-Vina/blob/8eb40404f4f45608acb3b01427587ac049f27c1f/example/mulitple_ligands_docking/solution/5x72_ligand_p69.pdbqt) in the same release.
