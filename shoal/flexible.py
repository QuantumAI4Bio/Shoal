"""Prepare Vina-style flexible receptor side chains for joint GPU docking."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .structure import (
    AD4Atoms, Ligand, Receptor, SminaAtoms, _ad4_types, _atom, _bond_neighborhood,
    _bonds, _coordinate_lines, _parse_torsion_tree, _pdbqt_charges, _read_rigid_atoms,
    _smina_types, _types, _variable_distances,
)

MAX_FLEX_ATOMS = 256
MAX_FLEX_TORSIONS = 96


@dataclass(frozen=True)
class FlexibleReceptor:
    """Store split receptor topology, flexible atoms, and their allowed contacts."""

    rigid: Receptor | None
    lines: list[str]
    atom_lines: list[int]
    coords: np.ndarray
    types: np.ndarray
    axes: np.ndarray
    affected: np.ndarray
    peers: list[list[int]]
    rigid_neighbors: list[list[int]]
    charges: np.ndarray | None
    ad4_types: np.ndarray | None

    def model(self, coords):
        """Render the flexible residue blocks using coordinates from one docked pose."""
        return "\n".join(_coordinate_lines(self.lines, self.atom_lines, coords)) + "\n"


@dataclass
class FlexibleJob:
    """Pack a ligand and the selected side-chain atoms into one docking input."""

    ligand: Ligand
    receptor: FlexibleReceptor
    coords: np.ndarray
    types: np.ndarray
    axes: np.ndarray
    affected: np.ndarray
    peers: list[list[int]]
    smina: SminaAtoms | None
    ad4: AD4Atoms | None

    @property
    def pivot(self):
        """Return the ligand's rotation center in the input structure."""
        return self.ligand.pivot


def _read_residues(path):
    """Parse paired BEGIN_RES and END_RES blocks and preserve atom line offsets."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    residues, atom_lines = [], []
    start = None
    for i, line in enumerate(lines):
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] == "BEGIN_RES" and start is None:
            start = i
        elif tokens[0] == "END_RES" and start is not None:
            if tokens[1:] != lines[start].split()[1:]:
                raise ValueError(f"{path}:{i + 1}: mismatched flexible residue")
            residue = _parse_torsion_tree(lines[start + 1:i], f"{path} residue on line {start + 1}",
                                          require_torsdof=False)
            residues.append(residue)
            atom_lines.extend(start + 1 + index for index in residue.atom_lines)
            start = None
        elif tokens[0] in {"BEGIN_RES", "END_RES", "MODEL", "ENDMDL"} or (
                start is None and tokens[0] not in {"REMARK", "WARNING", "TER", "END"}):
            raise ValueError(f"{path}:{i + 1}: expected one prepared flexible-receptor structure")
    if start is not None or not residues:
        raise ValueError(f"{path}: incomplete or missing BEGIN_RES blocks")
    return lines, atom_lines, residues


def _identity(record):
    """Identify a receptor atom by its atom and residue fields."""
    return record[12:16].strip(), record[17:27].strip()


def _join_residues(residues):
    """Combine residue-local torsion trees into shared coordinates, axes, and masks."""
    counts = [len(residue.coords) for residue in residues]
    num_torsions = sum(len(residue.axes) for residue in residues)
    if sum(counts) >= MAX_FLEX_ATOMS or num_torsions > MAX_FLEX_TORSIONS:
        raise ValueError("Flexible residues exceed the supported atom or torsion capacity")
    positions = np.concatenate([residue.coords for residue in residues])
    axes = np.concatenate([residue.axes + start for residue, start in
                           zip(residues, np.cumsum([0, *counts[:-1]]), strict=True)])
    affected = np.zeros((num_torsions, len(positions)), dtype=bool)
    offset, branch = 0, 0
    for residue, count in zip(residues, counts, strict=True):
        torsions = len(residue.axes)
        affected[branch:branch + torsions, offset:offset + count] = residue.affected
        offset += count
        branch += torsions
    affected[np.arange(num_torsions)[:, None], axes] = False
    return positions, axes.astype(np.int32), affected


def read_flexible_receptor(rigid_path, flex_path, *, scoring="vina"):
    """Read split receptor inputs and find contacts for moving side-chain atoms."""
    ad4 = scoring == "ad4"
    smina_solvation = scoring == "dkoes_scoring"
    if ad4:
        rigid_xyz, rigid_kinds, rigid_records = np.empty((0, 3), dtype=np.float32), (), []
    else:
        rigid_xyz, rigid_kinds, rigid_records = _read_rigid_atoms(rigid_path)
    lines, atom_lines, residues = _read_residues(flex_path)
    flex_records = [lines[index] for index in atom_lines]
    flex_ids = [_identity(record) for record in flex_records]
    if len(set(flex_ids)) != len(flex_ids) or set(flex_ids) & {_identity(record) for record in rigid_records}:
        raise ValueError("Rigid and flexible receptor files must contain disjoint atom records")
    flex_xyz, axes, affected = _join_residues(residues)
    movable = affected.any(axis=0)
    rigid_count = len(rigid_xyz)
    kinds = (*rigid_kinds, *(_atom(record)[2] for record in flex_records))
    coords = np.concatenate((rigid_xyz, flex_xyz))
    bonds = _bonds(coords, kinds, axes=axes + rigid_count)
    types = _types(kinds, bonds)
    if smina_solvation:
        types = _smina_types(types, kinds)
    rigid_types, flex_types = types[:rigid_count], types[rigid_count:]
    rigid_heavy, flex_heavy = rigid_types >= 0, flex_types >= 0
    if (not ad4 and not rigid_heavy.any()) or not (movable & flex_heavy).any():
        raise ValueError("Flexible docking requires rigid receptor atoms and a movable heavy side-chain atom")
    if any(index < rigid_count for atom in np.flatnonzero(movable)
           for index in bonds[rigid_count + atom]):
        raise ValueError("A moving side-chain atom is covalently attached to the rigid receptor")

    charges = flex_charges = ad4_types = None
    if ad4:
        ad4_types = _ad4_types(kinds)
        flex_charges = _pdbqt_charges(flex_records, "AutoDock4")
    if smina_solvation:
        charges = _pdbqt_charges((line for line, heavy in zip(rigid_records, rigid_heavy, strict=True) if heavy),
                                 "dkoes_scoring")
        flex_charges = np.zeros(len(flex_xyz), dtype=np.float32)
        flex_charges[flex_heavy] = _pdbqt_charges(
            (line for line, heavy in zip(flex_records, flex_heavy, strict=True) if heavy), "dkoes_scoring")
    rigid = None if ad4 else Receptor(rigid_xyz[rigid_heavy], rigid_types[rigid_heavy], charges)
    heavy_indices = np.flatnonzero(rigid_heavy)
    variable = _variable_distances(axes, affected)
    peers, neighbors = [], []
    enabled = np.ones(len(flex_heavy), dtype=bool) if ad4 else flex_heavy
    for atom, active in enumerate(enabled):
        if not active:
            peers.append([])
            neighbors.append([])
            continue
        excluded = _bond_neighborhood(bonds, rigid_count + atom)
        peers.append([j for j in np.flatnonzero(variable[atom] & enabled)
                      if rigid_count + j not in excluded])
        if ad4 or not movable[atom]:
            neighbors.append([])
            continue
        # Rotating nested branches can reach no further than the sum of
        # distances between their pivots and the final atom.
        pivots = flex_xyz[axes[affected[:, atom], 0]]
        reach = np.linalg.norm(np.diff(np.vstack((pivots, flex_xyz[atom])), axis=0), axis=1).sum()
        near = np.linalg.norm(rigid.coords - pivots[0], axis=1) <= reach + 8.001
        neighbors.append([j for j in np.flatnonzero(near) if heavy_indices[j] not in excluded])
    return FlexibleReceptor(rigid, lines, atom_lines, flex_xyz, flex_types, axes, affected,
                           peers, neighbors, flex_charges, ad4_types)


def join_ligand(ligand, receptor):
    """Append receptor torsions and atoms to the ligand's GPU job layout."""
    atoms, torsions = len(ligand.coords), len(ligand.axes)
    total_atoms = atoms + len(receptor.coords)
    total_torsions = torsions + len(receptor.axes)
    if total_atoms > MAX_FLEX_ATOMS or total_torsions > MAX_FLEX_TORSIONS:
        raise ValueError(f"Ligand plus flexible residues exceed {MAX_FLEX_ATOMS} atoms "
                         f"or {MAX_FLEX_TORSIONS} torsions")
    affected = np.zeros((total_torsions, total_atoms), dtype=bool)
    affected[:torsions, :atoms] = ligand.affected
    affected[torsions:, atoms:] = receptor.affected
    ad4 = receptor.ad4_types is not None
    ligand_types = ligand.ad4.types if ad4 else ligand.types
    flex_types = receptor.ad4_types if ad4 else receptor.types
    ligand_active = np.flatnonzero(ligand_types >= 0).tolist()
    flex_active = (np.flatnonzero(flex_types >= 0) + atoms).tolist()
    ligand_pairs = ligand.ad4.peers if ad4 else ligand.peers
    peers = [row + flex_active if ligand_types[i] >= 0 else [] for i, row in enumerate(ligand_pairs)]
    peers.extend([j + atoms for j in row] + ligand_active if flex_types[i] >= 0 else []
                 for i, row in enumerate(receptor.peers))
    smina = ligand.smina
    ad4_atoms = None
    if ad4:
        ad4_atoms = replace(ligand.ad4, types=np.concatenate((ligand.ad4.types, flex_types)),
                            charges=np.concatenate((ligand.ad4.charges, receptor.charges)), peers=peers)
    elif receptor.charges is not None:
        smina = replace(smina, types=np.concatenate((smina.types, receptor.types)),
                        charges=np.concatenate((smina.charges, receptor.charges)))
    return FlexibleJob(ligand, receptor, np.concatenate((ligand.coords, receptor.coords)),
                       np.concatenate((ligand.types, receptor.types)),
                       np.concatenate((ligand.axes, receptor.axes + atoms)), affected, peers, smina, ad4_atoms)
