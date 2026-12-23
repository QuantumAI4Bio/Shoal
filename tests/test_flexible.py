"""Tests for split-receptor parsing and GPU optimization of side-chain torsions."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from shoal.engine import DockingSession, Pose, Result, Search, devices
from shoal.flexible import read_flexible_receptor
from shoal.gnina import GninaRescorer
from shoal.structure import read_ligand


def _record(serial, name, residue, number, xyz, kind):
    """Build one fixed-width PDBQT atom record for the test fixtures."""
    position = "".join(f"{value:8.3f}" for value in xyz)
    return (f"ATOM  {serial:5d} {name:>4s} {residue} A{number:4d}    "
            f"{position}  1.00  0.00     0.000 {kind} \n")


def _system(directory):
    """Write a one-rotor serine side chain, rigid receptor, and carbon ligand."""
    rigid, flex, ligand = (directory / f"{name}.pdbqt" for name in ("rigid", "flex", "ligand"))
    rigid.write_text(_record(5, "N", "SER", 1, (-1.4, 0, 0), "N") +
                     _record(6, "CA", "GLY", 2, (3, 4, 1), "C"))
    flex.write_text("BEGIN_RES SER A 1\nROOT\n" +
                    _record(1, "CA", "SER", 1, (0, 0, 0), "C") + "ENDROOT\nBRANCH 1 2\n" +
                    _record(2, "CB", "SER", 1, (1.5, 0, 0), "C") +
                    _record(3, "OG", "SER", 1, (1.5, 1.4, 0), "OA") +
                    "ENDBRANCH 1 2\nEND_RES SER A 1\n")
    ligand.write_text("ROOT\n" + _record(1, "C", "UNL", 1, (1.5, 2.5, 0.5), "C") +
                      "ENDROOT\nTORSDOF 0\n")
    return rigid, flex, ligand


def _write_rotors(path, origins):
    """Write independent serine rotors with distal oxygens off their axes."""
    with path.open("w") as stream:
        for residue, (x, y) in enumerate(origins, 1):
            stream.write(f"BEGIN_RES SER A {residue}\nROOT\n")
            stream.write(_record(1, "CA", "SER", residue, (x, y, 0), "C"))
            stream.write("ENDROOT\nBRANCH 1 2\n")
            stream.write(_record(2, "CB", "SER", residue, (x + 1.5, y, 0), "C"))
            stream.write(_record(3, "OG", "SER", residue, (x + 1.5, y + 1.4, 0), "OA"))
            stream.write(f"ENDBRANCH 1 2\nEND_RES SER A {residue}\n")


class FlexibleInputTests(unittest.TestCase):
    """Test flexible-receptor input validation and GNINA receptor assembly."""

    def test_checks_split_receptor_and_excludes_bonded_neighbors(self):
        """Reject duplicate atom records and exclude nearby bonded atoms from scoring."""
        with TemporaryDirectory() as folder:
            rigid, flex, _ = _system(Path(folder))
            parsed = read_flexible_receptor(rigid, flex)
            np.testing.assert_array_equal(parsed.affected, [[False, False, True]])
            self.assertEqual(parsed.rigid_neighbors, [[], [], [1]])
            with rigid.open("a") as stream:
                stream.write(_record(7, "CA", "SER", 1, (0, 0, 0), "C"))
            with self.assertRaisesRegex(ValueError, "disjoint"):
                read_flexible_receptor(rigid, flex)

    def test_gnina_scores_each_pose_with_its_matching_receptor(self):
        """Check that GNINA sees the moved side chains belonging to each pose."""
        with TemporaryDirectory() as folder:
            rigid, flex, ligand_path = _system(Path(folder))
            receptor = read_flexible_receptor(rigid, flex)
            ligand = read_ligand(ligand_path)
            moved = receptor.coords.copy()
            moved[2, 1] = -1.4
            poses = [Pose(ligand.coords, -9, -9, 0, 0, 0, flex_coords=receptor.coords),
                     Pose(ligand.coords, -8, -8, 0, 0, 0, flex_coords=moved)]
            result = Result(ligand, poses, {}, flex=receptor)
            observed = []

            def gnina_response(args, *, cwd, **kwargs):
                """Inspect the reconstructed receptor and score the two conformations differently."""
                self.assertEqual(args.count("--ligand"), 1)
                records = Path(args[args.index("--receptor") + 1]).read_text().splitlines()
                self.assertEqual(len(records), 5)
                self.assertEqual(len({line[6:11] for line in records}), 5)
                oxygen = next(line for line in records if line[12:16].strip() == "OG")
                y = float(oxygen[38:46])
                observed.append(y)
                score = 0.8 if y < 0 else 0.2
                (cwd / "scored.pdbqt").write_text(f"MODEL 1\nREMARK CNNscore {score}\nENDMDL\n")
                return subprocess.CompletedProcess(args, 0, "")

            with patch("shoal.gnina.subprocess.run", side_effect=gnina_response):
                best, = GninaRescorer(sys.executable, rigid).rescore([result], num_modes=1)[0].poses
            self.assertEqual(observed, [1.4, -1.4])
            np.testing.assert_array_equal(best.flex_coords, moved)
            self.assertEqual(best.cnn_score, 0.8)


class FlexibleDockingTests(unittest.TestCase):
    """Exercise side-chain motion and packed job offsets on an OpenCL GPU."""

    def setUp(self):
        """Skip GPU cases when the OpenCL runtime exposes no GPU."""
        try:
            available = devices()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        if not available:
            self.skipTest("No OpenCL GPU")

    def test_gpu_rotates_side_chain_and_keeps_anchors_fixed(self):
        """Verify that only movable atoms rotate and that single and batch runs agree."""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            rigid, flex, ligand = _system(root)
            session = DockingSession(rigid, (1.5, 1, 0), (10, 10, 10), flex=flex)
            job = session.prepare_ligand(ligand)
            state = np.zeros((2, 8), dtype=np.float32)
            state[:, :3] = job.pivot
            state[:, 6] = 1
            state[1, 7] = np.pi / 2
            evaluated = session._relax(state, job, session._ligand_buffers(job), 0, 0, exact=True)
            positions = session._coordinates(evaluated)[:, 1:, :3]
            np.testing.assert_array_equal(positions[:, :2], np.broadcast_to(job.receptor.coords[:2], (2, 2, 3)))
            np.testing.assert_allclose(positions[1, 2], [1.5, 0, 1.4], atol=1e-6)
            self.assertNotAlmostEqual(*evaluated.scores[:, 0], places=3)

            search = Search(starts=32, steps=8, rounds=1, finalists=8, refine_steps=4)
            result = session.dock(ligand, search=search, num_modes=1)
            batch = session.dock_many([ligand, ligand], search=search, num_modes=1)
            for item in batch:
                self.assertEqual(item.poses[0].affinity, result.poses[0].affinity)
                np.testing.assert_array_equal(item.poses[0].flex_coords, result.poses[0].flex_coords)
            output = root / "out.pdbqt"
            result.write(output)
            self.assertIn("BEGIN_RES SER A 1", output.read_text())

    def test_ad4_uses_maps_for_the_moving_side_chain(self):
        """Check the moving oxygen's expected energy at two locations in the AD4 maps."""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            _, flex, ligand = _system(root)
            header = ("GRID_PARAMETER_FILE receptor.gpf\nGRID_DATA_FILE receptor.maps.fld\n"
                      "MACROMOLECULE receptor.pdbqt\nSPACING 1.0\nNELEMENTS 10 10 10\nCENTER 1.5 1 0\n")
            for kind in ("C", "OA", "e", "d"):
                values = (f"{z / 10}\n" for z in range(11) for _ in range(121)) if kind == "OA" else ["0\n"] * 1331
                (root / f"receptor.{kind}.map").write_text(header + "".join(values))
            session = DockingSession(scoring="ad4", maps=root / "receptor", flex=flex)
            job = session.prepare_ligand(ligand)
            session.prepare_maps(session._types_for_maps(job))
            state = np.zeros((2, 8), dtype=np.float32)
            state[:, :3] = job.pivot
            state[:, 6] = 1
            state[1, 7] = np.pi / 2
            result = session._relax(state, job, session._ligand_buffers(job), 0, 0, exact=True)
            # There is no variable intraligand or intra-residue pair in this
            # system. The side-chain OA map adds to the second score component.
            expected = [0.5 / 1.0005, 0.64 / 1.00064]
            np.testing.assert_allclose(result.scores[:, 1], expected, atol=1e-6)

    def test_wide_torsion_masks_and_batched_offsets(self):
        """Verify coordinate and score parity with torsion indices beyond 32."""
        with TemporaryDirectory() as folder:
            rigid, flex, ligand = _system(Path(folder))
            with flex.open("w") as stream:
                for index in range(65):
                    residue = index + 1
                    x = 5.0 * index
                    stream.write(f"BEGIN_RES SER A {residue}\nROOT\n")
                    stream.write(_record(1, "CA", "SER", residue, (x, 0, 0), "C"))
                    stream.write("ENDROOT\nBRANCH 1 2\n")
                    stream.write(_record(2, "CB", "SER", residue, (x + 1.5, 0, 0), "C"))
                    stream.write(_record(3, "OG", "SER", residue, (x + 1.5, 1.4, 0), "OA"))
                    stream.write(f"ENDBRANCH 1 2\nEND_RES SER A {residue}\n")
            session = DockingSession(rigid, (1.5, 1, 0), (10, 10, 10), flex=flex)
            job = session.prepare_ligand(ligand)
            state = np.zeros((1, 7 + len(job.axes)), dtype=np.float32)
            state[0, :3] = job.pivot
            state[0, 6] = 1
            rotors = np.array([31, 32, 64])
            state[0, 7 + rotors] = np.pi / 2
            single = session._relax(state, job, session._ligand_buffers(job), 1, 0, exact=True)
            coords = session._coordinates(single)
            np.testing.assert_allclose(coords[0, 1 + 3 * rotors + 2, 1:3], [[0, 1.4]] * 3, atol=1e-6)
            batched = session._relax_many([state, state], [job, job],
                                          session._batch_buffers([job, job]), 1, 0, exact=True)
            for item in batched:
                np.testing.assert_array_equal(item.scores, single.scores)
                np.testing.assert_array_equal(session._coordinates(item), coords)


class FlexibleExportTests(unittest.TestCase):
    """Check that exported coordinates represent the best-scoring torsions."""

    def _check_export(self, backend):
        """Check both refinement paths around the workgroup-width boundary."""
        try:
            available = devices(backend)
        except RuntimeError as exc:
            self.skipTest(str(exc))
        if not available:
            self.skipTest(f"No {backend} GPU")

        for torsions in (32, 33, 65):
            with self.subTest(torsions=torsions), TemporaryDirectory() as folder:
                root = Path(folder)
                _, flex, ligand = _system(root)
                # Keep every side chain and the ligand outside the AD4 pair cutoff.
                ligand.write_text("ROOT\n" + _record(1, "C", "UNL", 1, (-22, 0, 0), "C") +
                                  "ENDROOT\nTORSDOF 0\n")
                _write_rotors(flex, ((24 * (i % 9), 24 * (i // 9)) for i in range(torsions)))

                # An |z| map moves the distal oxygen toward z=0. The larger
                # nonzero step overshoots the minimum and must export the first state.
                upper_x, upper_y = 24 * 8 + 4, 24 * ((torsions - 1) // 9) + 4
                nx = upper_x + 24
                ny = upper_y + 2
                header = ("GRID_PARAMETER_FILE receptor.gpf\nGRID_DATA_FILE receptor.maps.fld\n"
                          "MACROMOLECULE receptor.pdbqt\nSPACING 1.0\n"
                          f"NELEMENTS {nx} {ny} 4\n"
                          f"CENTER {(upper_x - 24) / 2} {(upper_y - 2) / 2} 0\n")
                for kind in ("C", "OA", "e", "d"):
                    values = (f"{abs(z) if kind == 'OA' else 0}\n" * ((nx + 1) * (ny + 1))
                              for z in range(-2, 3))
                    (root / f"receptor.{kind}.map").write_text(header + "".join(values))
                session = DockingSession(scoring="ad4", maps=root / "receptor", flex=flex,
                                         backend=backend, device=0)
                job = session.prepare_ligand(ligand)
                self.assertEqual(len(job.axes), torsions)
                session.prepare_maps(session._types_for_maps(job))
                state = np.zeros((1, 7 + torsions), dtype=np.float32)
                state[0, :3] = job.pivot
                state[0, 6] = 1
                state[0, 7:] = 0.05
                buffers = session._ligand_buffers(job)
                small = session._relax(state, job, buffers, 1, 0.05, exact=True, coordinates=False)
                self.assertTrue(np.all(small.states[:, 7:] < state[:, 7:]))
                single = session._relax(state, job, buffers, 1, 1.0, exact=True)
                self.assertGreater(single.scores[0, 1], small.scores[0, 1])
                jobs = [job, job]
                batch = session._relax_many([state, state], jobs, session._batch_buffers(jobs),
                                            1, 1.0, exact=True)
                for result in (single, *batch):
                    np.testing.assert_array_equal(result.states, state)
                    np.testing.assert_array_equal(result.scores, single.scores)
                    angles = result.states[0, 7:]
                    expected = job.receptor.coords.copy()
                    pivots, oxygens = expected[::3], expected[2::3]
                    radii = oxygens[:, 1] - pivots[:, 1]
                    oxygens[:, 1] = pivots[:, 1] + radii * np.cos(angles)
                    oxygens[:, 2] = radii * np.sin(angles)
                    np.testing.assert_allclose(session._coordinates(result)[0, 1:, :3],
                                               expected, atol=2e-5, rtol=0)

    def test_opencl_exports_best_state(self):
        """Check single and batched pose export on OpenCL."""
        self._check_export("opencl")

    def test_cuda_exports_best_state(self):
        """Check single and batched pose export on CUDA."""
        self._check_export("cuda")
