"""Rescore Shoal's final poses using an installed GNINA executable."""

from dataclasses import replace
from itertools import groupby, islice
from math import isfinite
from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory

from .engine import _ELEMENTS, _rmsd
from .flexible import _identity
from .structure import _coordinate_lines, _read_rigid_atoms


def _scores(path):
    """Read and validate CNNscore and optional CNNaffinity from each output model."""
    scores = []
    current = None
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "MODEL":
                if current is not None:
                    raise ValueError("Unclosed GNINA output model")
                current = {}
            elif parts[0] == "ENDMDL":
                if current is None or "CNNscore" not in current:
                    raise ValueError("GNINA output model is missing CNNscore")
                score = current["CNNscore"]
                if not 0 <= score <= 1:
                    raise ValueError("GNINA CNNscore is outside [0, 1]")
                scores.append((score, current.get("CNNaffinity")))
                current = None
            elif current is not None and parts[0] == "REMARK" and len(parts) >= 2:
                name = parts[1].rstrip(":")
                if name in ("CNNscore", "CNNaffinity"):
                    if name in current or len(parts) != 3:
                        raise ValueError(f"Invalid GNINA {name} remark")
                    value = float(parts[2])
                    if not isfinite(value):
                        raise ValueError(f"Non-finite GNINA {name}")
                    current[name] = value
    if current is not None:
        raise ValueError("Unclosed GNINA output model")
    return scores


class GninaRescorer:
    """Rank retained Shoal poses by calling an installed GNINA executable."""

    def __init__(self, executable, receptor, model="default"):
        """Resolve the external executable and receptor and select a CNN model."""
        resolved = which(str(executable))
        if resolved is None:
            raise ValueError(f"GNINA executable not found: {executable}")
        self.executable = str(Path(resolved).resolve())
        self.receptor = Path(receptor).resolve(strict=True)
        self.model = model
        self._rigid_records = None
        self._rigid_ids = None

    def _receptor_pose(self, result, pose):
        """Reassemble the rigid and moved side-chain atoms for one pose's GNINA input."""
        if self._rigid_records is None:
            if self.receptor.suffix.lower() != ".pdbqt":
                raise ValueError("GNINA flexible rescoring requires the paired rigid receptor PDBQT")
            _, _, self._rigid_records = _read_rigid_atoms(self.receptor)
            self._rigid_ids = {_identity(record) for record in self._rigid_records}
        flex = result.flex
        lines = _coordinate_lines(flex.lines, flex.atom_lines, pose.flex_coords)
        moved = [lines[i] for i in flex.atom_lines]
        if any(_identity(record) in self._rigid_ids for record in moved):
            raise ValueError("GNINA requires disjoint rigid and flexible receptor atom records")
        if len(self._rigid_records) + len(moved) > 99999:
            raise ValueError("Combined receptor exceeds the PDBQT atom serial field width")
        return "".join(f"{line[:6]}{i:5d}{line[11:]}\n"
                       for i, line in enumerate((*self._rigid_records, *moved), start=1))

    def _score_chunk(self, poses, *, receptor_text=None):
        """Run GNINA in a temporary directory and return one score tuple per input pose."""
        with TemporaryDirectory(prefix="shoal-gnina-") as folder:
            work = Path(folder)
            receptor = self.receptor
            if receptor_text is not None:
                receptor = work / "receptor.pdbqt"
                receptor.write_text(receptor_text, encoding="utf-8")
            args = [self.executable, "--receptor", str(receptor), "--score_only",
                    "--cnn_scoring", "rescore", "--cnn", self.model, "--out", "scored.pdbqt"]
            for number, (ligand, pose) in enumerate(poses):
                name = f"pose-{number}.pdbqt"
                model = ligand.model(pose.coords, 1, pose.affinity, 0.0, 0.0)
                # GNINA's PDBQT input accepts one prepared pose per file.
                lines = (line for line in model.splitlines()[1:-1]
                         if not line.startswith(("REMARK CNNscore", "REMARK CNNaffinity")))
                (work / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
                args.extend(("--ligand", name))
            proc = subprocess.run(args, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace")
            if proc.returncode or not (work / "scored.pdbqt").is_file():
                details = proc.stdout.strip()[-1600:]
                raise RuntimeError(f"GNINA did not produce scores (exit {proc.returncode}). {details}")
            scores = _scores(work / "scored.pdbqt")
            if len(scores) != len(poses):
                raise RuntimeError(f"GNINA returned {len(scores)} scores for {len(poses)} poses")
            return scores

    def rescore(self, results, *, num_modes=None):
        """Return modes ranked by descending CNNscore, optionally keeping fewer modes."""
        if num_modes is not None and num_modes < 1:
            raise ValueError("num_modes must be positive")
        results = list(results)
        candidates = ((result, pose) for result in results for pose in result.poses)
        scores = []
        for flexible, group in groupby(candidates, key=lambda candidate: candidate[0].flex is not None):
            if flexible:
                # Each pose has its own receptor geometry.
                for result, pose in group:
                    scores.extend(self._score_chunk([(result.ligand, pose)],
                                                     receptor_text=self._receptor_pose(result, pose)))
            else:
                # Bound command-line length and temporary files for large batches.
                fixed = ((result.ligand, pose) for result, pose in group)
                while chunk := list(islice(fixed, 128)):
                    scores.extend(self._score_chunk(chunk))
        cursor = iter(scores)
        rescored = []
        for result in results:
            poses = [replace(pose, cnn_score=score, cnn_affinity=affinity)
                     for pose, (score, affinity) in zip(result.poses, islice(cursor, len(result.poses)), strict=True)]
            poses.sort(key=lambda pose: pose.cnn_score, reverse=True)
            heavy = result.ligand.types >= 0
            elements = _ELEMENTS[result.ligand.types[heavy]]
            best = poses[0].coords[heavy]
            modes = []
            for pose in poses[:num_modes]:
                lower, upper = _rmsd(best, pose.coords[heavy], elements)
                modes.append(replace(pose, rmsd_lower=lower, rmsd_upper=upper))
            rescored.append(replace(result, poses=modes))
        return rescored
