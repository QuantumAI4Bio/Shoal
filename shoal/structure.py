"""Prepared PDBQT structures and internal degrees of freedom."""

from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np


_COVALENT = {
    "C": .77, "A": .77, "N": .75, "NA": .75, "O": .73, "OA": .73,
    "P": 1.06, "S": 1.02, "SA": 1.02, "H": .37, "HD": .37,
    "F": .71, "Cl": .99, "Br": 1.14, "I": 1.33,
    "Mg": 1.30, "Mn": 1.39, "Zn": 1.31, "Ca": 1.74, "Fe": 1.25,
}
_OTHER_METALS = {"Cu", "Na", "K", "Hg", "Co", "U", "Cd", "Ni"}
_FIXED_TYPES = {"H": -1, "HD": -1, "S": 10, "SA": 10, "P": 11,
                "F": 12, "Cl": 13, "Br": 14, "I": 15}
_CANONICAL = {name: name for name in _COVALENT.keys() | _OTHER_METALS}
_CANONICAL["Se"] = "S"
_HYDROGENS = {"H", "HD"}
_CARBONS = {"C", "A"}

# Keep this order aligned with the AutoDock4 parameter table in docking.cl.
AD4_TYPES = ("C", "A", "N", "O", "P", "S", "H", "F", "I", "NA", "OA", "SA",
             "HD", "Mg", "Mn", "Zn", "Ca", "Fe", "Cl", "Br")
_AD4_TYPE_INDEX = {kind: index for index, kind in enumerate(AD4_TYPES)}
# The charge-dependent smina preset distinguishes aromatic carbons and metals
# with different solvation volumes. These IDs follow the 17 Shoal XS types.
_SMINA_EXTRA_TYPES = {kind: index for index, kind in enumerate(("A", "Mg", "Mn", "Zn", "Ca", "Fe"), 17)}
SMINA_CHARGE_MAP = 17 + len(_SMINA_EXTRA_TYPES)

MAX_ATOMS = 128
MAX_TORSIONS = 32


@dataclass
class Receptor:
    """Store receptor coordinates, scoring types, and optional partial charges."""

    coords: np.ndarray
    types: np.ndarray
    charges: np.ndarray | None = None


@dataclass
class AD4Atoms:
    """Store AutoDock4 types, charges, interacting pairs, and torsional degrees of freedom."""

    types: np.ndarray
    charges: np.ndarray
    peers: list[list[int]]
    torsdof: int


@dataclass
class SminaAtoms:
    """Store smina's rotor count and optional solvation types and charges."""

    rotors: int
    types: np.ndarray | None
    charges: np.ndarray | None


@dataclass
class Ligand:
    """Store a parsed PDBQT ligand with scoring topology and output record order."""

    coords: np.ndarray
    types: np.ndarray
    axes: np.ndarray
    affected: np.ndarray
    peers: list[list[int]]
    pivot: np.ndarray
    normalization: float
    lines: list[str]
    atom_lines: list[int]
    ad4: AD4Atoms | None = None
    smina: SminaAtoms | None = None

    def model(self, coords, number, affinity, rmsd_lower, rmsd_upper, *,
              cnn_score=None, cnn_affinity=None):
        """Write a numbered PDBQT model with coordinates and available scores."""
        lines = _coordinate_lines(self.lines, self.atom_lines, coords)
        remark = f"REMARK VINA RESULT: {affinity:9.3f} {rmsd_lower:9.3f} {rmsd_upper:9.3f}"
        if cnn_score is not None:
            remark += f"\nREMARK CNNscore {cnn_score:.8g}"
        if cnn_affinity is not None:
            remark += f"\nREMARK CNNaffinity {cnn_affinity:.8g}"
        if cnn_score is not None:
            lines = [line for line in lines if not line.startswith(("REMARK CNNscore", "REMARK CNNaffinity"))]
        return "\n".join([f"MODEL {number:>8}", remark, *lines, "ENDMDL", ""])


def _coordinate_lines(lines, atom_lines, coords):
    """Replace fixed-width XYZ columns while preserving non-coordinate fields."""
    lines = lines.copy()
    for index, xyz in zip(atom_lines, coords, strict=True):
        fields = [f"{value:8.3f}" for value in xyz]
        if any(len(field) != 8 for field in fields):
            raise ValueError("Pose coordinate exceeds the PDBQT field width")
        lines[index] = lines[index][:30] + "".join(fields) + lines[index][54:]
    return lines


def _atom(line):
    """Parse an atom serial, finite XYZ coordinates, and its canonical AutoDock type."""
    name = line[77:].strip()
    # AutoDock's NA (acceptor nitrogen) and Na (sodium) are different types.
    kind = _CANONICAL.get(name)
    if kind is None:
        raise ValueError(f"Unsupported AutoDock atom type {name!r}")
    xyz = [float(line[start:start + 8]) for start in (30, 38, 46)]
    if not np.isfinite(xyz).all():
        raise ValueError("Atom coordinates must be finite")
    return int(line[6:11]), xyz, kind


def _bonds(coords, kinds, variable=None, axes=()):
    """Infer covalent neighbors from fixed distances and explicit torsion axes."""
    # A uniform spatial hash bounds the amount of work for large receptors.
    radii = [_COVALENT.get(kind, 1.75) for kind in kinds]
    coordinates = coords.tolist()
    bins = {}
    keys = np.floor(coords / 4).astype(np.int64)
    for i, key in enumerate(keys):
        bins.setdefault(tuple(key), []).append(i)
    offsets = list(product((-1, 0, 1), repeat=3))
    result = [set() for _ in kinds]
    adjacent = [{} for _ in kinds]
    for i, (x, y, z) in enumerate(coordinates):
        a, b, c = keys[i].tolist()
        for dx, dy, dz in offsets:
            for j in bins.get((a + dx, b + dy, c + dz), ()):
                if j <= i or (variable is not None and variable[i, j]):
                    continue
                u, v, w = coordinates[j]
                r2 = (x-u)**2 + (y-v)**2 + (z-w)**2
                if r2 < (1.1 * (radii[i] + 1.75))**2:
                    adjacent[i][j] = r2
                if r2 < (1.1 * (radii[j] + 1.75))**2:
                    adjacent[j][i] = r2
    for i, nearby in enumerate(adjacent):
        for j, r2 in nearby.items():
            if j <= i or r2 >= (1.1 * (radii[i] + radii[j]))**2:
                continue
            if any(distance < r2 and adjacent[j].get(k, np.inf) < r2
                   for k, distance in nearby.items()):
                continue
            result[i].add(j)
            result[j].add(i)
    for a, b in axes:
        result[a].add(b)
        result[b].add(a)
    return result


def _types(kinds, bonds):
    """Assign XS-style scoring types from atom kinds and bonded neighbors."""
    types = []
    for kind, neighbors in zip(kinds, bonds, strict=True):
        neighbor_types = {kinds[i] for i in neighbors}
        if kind in _CARBONS:
            xs = int(bool(neighbor_types.difference(_CARBONS, _HYDROGENS, _OTHER_METALS)))
        elif kind in {"N", "NA", "O", "OA"}:
            base = 2 if kind.startswith("N") else 6
            xs = base + int("HD" in neighbor_types) + 2 * int(kind.endswith("A"))
        else:
            xs = _FIXED_TYPES.get(kind, 16)
        types.append(xs)
    return np.asarray(types, dtype=np.int32)


def _pdbqt_charges(records, scoring):
    """Extract finite partial charges for a scoring function that requires them."""
    try:
        charges = np.asarray([float(line[68:76]) for line in records], dtype=np.float32)
    except ValueError as exc:
        raise ValueError(f"{scoring} requires a PDBQT partial charge for each scored atom") from exc
    if not np.isfinite(charges).all():
        raise ValueError(f"{scoring} partial charges must be finite")
    return charges


def _smina_types(types, kinds):
    """Apply smina's distinct aromatic-carbon and metal solvation types."""
    return np.asarray([_SMINA_EXTRA_TYPES.get(kind, index)
                       for kind, index in zip(kinds, types, strict=True)], dtype=np.int32)


def _read_rigid_atoms(path):
    """Read one rigid receptor and return coordinates, atom types, and source records."""
    path = Path(path)
    atoms, records = [], []
    for index, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        tag = line[:6].strip()
        if tag in {"ROOT", "BRANCH", "MODEL", "BEGIN_", "ENDMDL"}:
            raise ValueError(f"{path}:{index}: expected a single rigid receptor")
        if tag in {"ATOM", "HETATM"}:
            try:
                atoms.append(_atom(line))
                records.append(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{index}: {exc}") from exc
    if not atoms:
        raise ValueError(f"{path}: no receptor atoms")
    _, coords, kinds = zip(*atoms)
    return np.asarray(coords, dtype=np.float32), kinds, records


def read_receptor(path, *, smina_solvation=False):
    """Prepare receptor heavy atoms and optional smina solvation data for map building."""
    coords, kinds, records = _read_rigid_atoms(path)
    types = _types(kinds, _bonds(coords, kinds))
    if not (types >= 0).any():
        raise ValueError(f"{path}: no receptor heavy atoms")
    heavy = types >= 0
    if smina_solvation:
        charges = _pdbqt_charges((line for line, enabled in zip(records, heavy, strict=True) if enabled),
                                 "dkoes_scoring")
        return Receptor(coords[heavy], _smina_types(types, kinds)[heavy], charges)
    return Receptor(coords[heavy], types[heavy])


def _variable_distances(axes, affected):
    """Mark atom pairs whose separation can change under a torsion."""
    variable = np.zeros((affected.shape[1], affected.shape[1]), dtype=bool)
    for (a, b), moving in zip(axes, affected, strict=True):
        different = moving[:, None] != moving[None, :]
        different[[a, b], :] = False
        different[:, [a, b]] = False
        variable |= different
    return variable


def _bond_neighborhood(bonds, atom):
    """Return the atom and all neighbors reachable within three bonds."""
    near = {atom}
    for _ in range(3):
        near |= set().union(*(bonds[j] for j in near))
    return near


def _interacting_peers(bonds, variable, enabled):
    """Select scored, variable-distance pairs outside each atom's bond neighborhood."""
    peers = []
    for i, active in enumerate(enabled):
        if not active:
            peers.append([])
            continue
        near = _bond_neighborhood(bonds, i)
        peers.append([j for j in np.flatnonzero(variable[i] & enabled) if j not in near])
    return peers


def _ad4_types(kinds):
    """Convert PDBQT atom types to indices in the AutoDock4 map table."""
    try:
        return np.asarray([_AD4_TYPE_INDEX[kind] for kind in kinds], dtype=np.int32)
    except KeyError as exc:
        raise ValueError(f"Unsupported AutoDock4 atom type {exc.args[0]!r}") from exc


def prepare_ad4(ligand):
    """Keep the AD4 atom types, partial charges, and variable pairs including hydrogens."""
    if ligand.ad4 is not None:
        return ligand
    records = [ligand.lines[i] for i in ligand.atom_lines]
    kinds = [_CANONICAL.get(line[77:].strip(), line[77:].strip()) for line in records]
    types = _ad4_types(kinds)
    charges = _pdbqt_charges(records, "AutoDock4")
    torsdof = next((int(tokens[1]) for line in ligand.lines
                    if (tokens := line.split()) and tokens[0] == "TORSDOF"), None)
    if torsdof is None:
        raise ValueError("AutoDock4 requires a PDBQT TORSDOF record")
    variable = _variable_distances(ligand.axes, ligand.affected)
    bonds = _bonds(ligand.coords, kinds, variable, ligand.axes)
    peers = _interacting_peers(bonds, variable, np.ones(len(types), dtype=bool))
    return replace(ligand, ad4=AD4Atoms(types, charges, peers, torsdof))


def prepare_smina(ligand, *, solvation):
    """Add the smina rotor count and optional charge-dependent solvation inputs."""
    if ligand.smina is not None and (not solvation or ligand.smina.charges is not None):
        return ligand
    records = [ligand.lines[i] for i in ligand.atom_lines]
    kinds = [_CANONICAL[line[77:].strip()] for line in records]
    variable = _variable_distances(ligand.axes, ligand.affected)
    bonds = _bonds(ligand.coords, kinds, variable, ligand.axes)
    heavy = ligand.types >= 0
    degrees = np.asarray([sum(heavy[j] for j in neighbors) for neighbors in bonds])
    # smina's default fixes hydrogen-only torsions and counts both ends of a
    # heavy-atom rotor only when each end has more than one heavy neighbor.
    eligible = heavy & (degrees > 1)
    rotors = int(np.count_nonzero(eligible[ligand.axes].all(axis=1)))
    types = charges = None
    if solvation:
        types = _smina_types(ligand.types, kinds)
        charges = np.zeros(len(types), dtype=np.float32)
        charges[heavy] = _pdbqt_charges(
            (line for line, enabled in zip(records, heavy, strict=True) if enabled), "dkoes_scoring")
    return replace(ligand, smina=SminaAtoms(rotors, types, charges))


def read_ligand(path):
    """Read one prepared ligand PDBQT and construct its searchable torsion tree."""
    path = Path(path)
    return _parse_torsion_tree(path.read_text(encoding="utf-8-sig").splitlines(), path)


def _parse_torsion_tree(lines, path, *, require_torsdof=True):
    """Validate PDBQT branch nesting and derive geometry, scoring types, and pairs."""
    coords, kinds, atom_lines, fragments, root = [], [], [], [], []
    serials, branches, stack = {}, [], []
    in_root = root_seen = torsdof_seen = False
    for line_no, line in enumerate(lines):
        tokens = line.split()
        if not tokens:
            continue
        tag = tokens[0]
        try:
            if tag in {"ATOM", "HETATM"}:
                if not (in_root or stack):
                    raise ValueError("Atom outside ROOT or BRANCH")
                serial, xyz, kind = _atom(line)
                if serial in serials:
                    raise ValueError(f"Duplicate atom serial {serial}")
                idx = len(coords)
                serials[serial] = idx
                coords.append(xyz)
                kinds.append(kind)
                atom_lines.append(line_no)
                fragments.append(stack[-1] if stack else -1)
                if in_root:
                    root.append(idx)
            elif tag == "ROOT" and not root_seen and not stack:
                in_root = root_seen = True
            elif tag == "ENDROOT" and in_root and root:
                in_root = False
            elif tag == "BRANCH" and root_seen and not in_root and not torsdof_seen:
                a, b = map(int, tokens[1:])
                parent = stack[-1] if stack else -1
                if a not in serials or fragments[serials[a]] != parent or b in serials:
                    raise ValueError("Invalid BRANCH atom serials")
                branches.append([a, b, len(coords), None])
                stack.append(len(branches) - 1)
            elif tag == "ENDBRANCH" and stack:
                a, b = map(int, tokens[1:])
                branch_id = stack.pop()
                branch = branches[branch_id]
                if branch[:2] != [a, b] or b not in serials or fragments[serials[b]] != branch_id:
                    raise ValueError("Unmatched ENDBRANCH or missing axis atom")
                branch[3] = len(coords)
            elif tag == "TORSDOF" and root and not in_root and not stack and not torsdof_seen:
                if len(tokens) != 2 or int(tokens[1]) < 0:
                    raise ValueError("Invalid TORSDOF")
                torsdof_seen = True
            elif tag not in {"REMARK", "USER", "TER", "END"}:
                raise ValueError(f"Unexpected PDBQT record {tag!r}")
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no + 1}: {exc}") from exc
    if not root or (require_torsdof and not torsdof_seen) or in_root or stack:
        raise ValueError(f"{path}: incomplete PDBQT torsion tree")
    if len(coords) > MAX_ATOMS or len(branches) > MAX_TORSIONS:
        raise ValueError(f"{path}: ligand limit is {MAX_ATOMS} atoms and {MAX_TORSIONS} branches")

    coords = np.asarray(coords, dtype=np.float32)
    axes = np.asarray([(serials[a], serials[b]) for a, b, _, _ in branches],
                      dtype=np.int32).reshape(-1, 2)
    affected = np.zeros((len(branches), len(coords)), dtype=bool)
    for index, ((a, b), (_, _, start, stop)) in enumerate(zip(axes, branches, strict=True)):
        if np.linalg.norm(coords[b] - coords[a]) < 0.01:
            raise ValueError(f"{path}: coincident torsion axis atoms")
        affected[index, start:stop] = True

    variable = _variable_distances(axes, affected)
    bonds = _bonds(coords, kinds, variable, axes)
    types = _types(kinds, bonds)
    if not (types >= 0).any():
        raise ValueError(f"{path}: no ligand heavy atoms")
    peers = _interacting_peers(bonds, variable, types >= 0)
    heavy_neighbors = [sum(kinds[j] not in _HYDROGENS for j in row) for row in bonds]
    n_rotors = sum(
        0.5 * (int(heavy_neighbors[a] > 1) + int(heavy_neighbors[b] > 1))
        for a, b in axes if types[a] >= 0 and types[b] >= 0
    )
    pivot = coords[root].mean(axis=0)
    return Ligand(coords, types, axes, affected, peers, pivot,
                  1.0 + 0.05846 * n_rotors, lines, atom_lines)
