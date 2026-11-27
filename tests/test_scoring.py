"""Numerical and input-validation tests for the supported empirical scorers."""

from math import exp
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from shoal.autogrid import AutoGrid, MAP_TYPES
from shoal.engine import DockingSession, Search, devices


def _map(directory, kind, values, center="0.5 0.5 0.5"):
    """Write a two-by-two-by-two AutoGrid4 fixture with the supplied node values."""
    path = directory / f"target.{kind}.map"
    header = ("GRID_PARAMETER_FILE target.gpf\nGRID_DATA_FILE target.maps.fld\n"
              "MACROMOLECULE target.pdbqt\nSPACING 1.0\nNELEMENTS 1 1 1\n"
              f"CENTER {center}\n")
    path.write_text(header + "".join(f"{value}\n" for value in values), encoding="ascii")


def _carbon(x, y=0, z=0, charge=0, kind="C"):
    """Format an atom record with a chosen position, partial charge, and type."""
    return (f"ATOM      1  C   UNL     1    {x:8.3f}{y:8.3f}{z:8.3f}"
            f"  1.00  0.00    {charge:6.3f} {kind} \n")


class AutoGridTests(unittest.TestCase):
    """Test parsing and consistency checks for AutoGrid4 map files."""

    def test_map_header_and_values(self):
        """Check the reference geometry, node order, and missing-map error."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            _map(directory, "e", range(8))
            _map(directory, "d", [0] * 8)
            maps = AutoGrid(directory / "target.maps.fld")
            self.assertEqual(maps.geometry, (1.0, (1, 1, 1), (0.5, 0.5, 0.5)))
            self.assertEqual(maps.read(MAP_TYPES.index("e")).tolist(), list(range(8)))
            with self.assertRaisesRegex(ValueError, r"Missing AutoGrid map.*target\.C\.map"):
                maps.require([MAP_TYPES.index("C")])

    def test_rejects_inconsistent_geometry_and_truncated_map(self):
        """Reject maps that disagree with the box or contain too few nodes."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            _map(directory, "e", [0] * 8)
            _map(directory, "d", [0] * 8, center="1 1 1")
            _map(directory, "C", [0] * 7)
            maps = AutoGrid(directory / "target")
            with self.assertRaisesRegex(ValueError, "geometry differs"):
                maps.read(MAP_TYPES.index("d"))
            with self.assertRaisesRegex(ValueError, "expected 8"):
                maps.read(MAP_TYPES.index("C"))


class GPUScoringTests(unittest.TestCase):
    """Compare OpenCL scores against analytically computable fixtures."""

    @classmethod
    def setUpClass(cls):
        """Skip numeric GPU tests when no OpenCL GPU is available."""
        try:
            available = devices()
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        if not available:
            raise unittest.SkipTest("No OpenCL GPU")

    def test_vinardo_and_custom_vina_weights(self):
        """Check Vina and Vinardo pair energies and that zeroed weights remove contacts."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            receptor, ligand = directory / "receptor.pdbqt", directory / "ligand.pdbqt"
            receptor.write_text(_carbon(0), encoding="ascii")
            ligand.write_text("ROOT\n" + _carbon(4.5) + "ENDROOT\nTORSDOF 0\n", encoding="ascii")
            box = ((2.5, 0, 0), (10, 10, 10))
            vina = DockingSession(receptor, *box)
            vinardo = DockingSession(receptor, *box, scoring="vinardo")
            custom = DockingSession(receptor, *box, vina_weights=(0, 0, 0, 0, 0))
            expected_vina = -0.035579 * exp(-4 * 0.7**2) - 0.005156 * exp(-0.25 * 2.3**2) - 0.035069 * 0.8
            expected_vinardo = -0.045 * exp(-1.5625 * 0.5**2) - 0.035 * 0.8
            self.assertAlmostEqual(vina.score_input(ligand), expected_vina, places=6)
            self.assertAlmostEqual(vinardo.score_input(ligand), expected_vinardo, places=6)
            self.assertEqual(custom.score_input(ligand), 0.0)

    def test_ad4_interpolates_each_grid_and_uses_partial_charge(self):
        """Check AD4 map interpolation, the charge-weighted sum, and batch pose parity."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            _map(directory, "C", [-2, -6] * 4)
            _map(directory, "e", [4] * 8)
            _map(directory, "d", [-1] * 8)
            ligand = directory / "ligand.pdbqt"
            ligand.write_text("ROOT\n" + _carbon(0.25, 0.5, 0.75, -0.5) +
                              "ENDROOT\nTORSDOF 2\n", encoding="ascii")
            session = DockingSession(scoring="ad4", maps=directory / "target")
            expected = -3 - 0.5 * 4 / 1.004 - 0.5 + 2 * 0.2983
            self.assertAlmostEqual(session.score_input(ligand), expected, places=5)

            other = directory / "positive.pdbqt"
            other.write_text("ROOT\n" + _carbon(0.75, 0.5, 0.25, 0.25) +
                             "ENDROOT\nTORSDOF 0\n", encoding="ascii")
            search = Search(starts=32, steps=3, rounds=0, finalists=8, refine_steps=4)
            batched = session.dock_many([ligand, other], search=search, num_modes=1)
            for path, result in zip((ligand, other), batched, strict=True):
                expected_pose = session.dock(path, search=search, num_modes=1).poses[0]
                self.assertEqual(result.poses[0].affinity, expected_pose.affinity)
                np.testing.assert_array_equal(result.poses[0].coords, expected_pose.coords)

    def test_smina_pair_energy_and_charge_map(self):
        """Check both smina presets and grid versus direct solvation scores."""
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            receptor, ligand = directory / "receptor.pdbqt", directory / "ligand.pdbqt"
            receptor.write_text(_carbon(0, charge=-0.2, kind="A"), encoding="ascii")
            ligand.write_text("ROOT\n" + _carbon(4.5, charge=0.45) + "ENDROOT\nTORSDOF 0\n",
                              encoding="ascii")
            box = ((2.5, 0, 0), (10, 10, 10))
            ratio4 = (3.8 / 4.5) ** 4
            vdw = ratio4**2 - 2 * ratio4
            solvation = 0.048934 * 33.51030 * (-0.00052 - 0.00143 + 0.01097 * (0.2 + 0.45))
            solvation *= exp(-(4.5 / 7.2)**2)
            expected = {"dkoes_scoring": (0.009900 * vdw + solvation, -2.469020),
                        "dkoes_fast": (0.008962 * vdw, -2.467357)}
            for mode, (energy, offset) in expected.items():
                with self.subTest(scoring=mode):
                    session = DockingSession(receptor, *box, spacing=0.5, scoring=mode)
                    self.assertAlmostEqual(session.score_input(ligand), energy + offset, places=6)
                    prepared = session.prepare_ligand(ligand)
                    session.prepare_maps(session._types_for_maps(prepared))
                    state = np.array([[4.5, 0, 0, 0, 0, 0, 1]], dtype=np.float32)
                    candidates = session._relax(state, prepared, session._ligand_buffers(prepared), 0, 0)
                    self.assertAlmostEqual(float(candidates.scores[0, 0]), energy, places=6)
