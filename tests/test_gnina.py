"""Tests for GNINA output parsing and reranking without an external installation."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from shoal.engine import Pose, Result
from shoal.gnina import GninaRescorer, _scores
from shoal.structure import read_ligand


class GninaTests(unittest.TestCase):
    """Check how GNINA scores are read and attached to Shoal poses."""

    def test_reranks_without_changing_empirical_energies(self):
        """Check that CNNscore changes the pose order while preserving Shoal affinities."""
        ligand = read_ligand(Path(__file__).resolve().parents[1] / "examples/1iep/ligand.pdbqt")
        first = Pose(ligand.coords, -9.0, -10.0, 1.0, 0.0, 0.0)
        second = Pose(ligand.coords + np.float32(1), -8.0, -9.0, 1.0, 1.0, 1.0)
        result = Result(ligand, [first, second], {})

        def gnina_response(args, *, cwd, **kwargs):
            """Verify score-only inputs and produce two mocked output models."""
            self.assertIn("--score_only", args)
            self.assertEqual(args[args.index("--cnn_scoring") + 1], "rescore")
            inputs = [args[i + 1] for i, flag in enumerate(args) if flag == "--ligand"]
            self.assertEqual(len(inputs), 2)
            for name in inputs:
                text = (cwd / name).read_text(encoding="utf-8")
                self.assertIn("ROOT", text)
                self.assertNotIn("MODEL", text)
            output = cwd / args[args.index("--out") + 1]
            output.write_text("MODEL 1\nREMARK CNNscore 0.15\nREMARK CNNaffinity 4.3\nENDMDL\n"
                              "MODEL 1\nREMARK CNNscore 0.84\nREMARK CNNaffinity 8.1\nENDMDL\n",
                              encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "")

        with patch("shoal.gnina.subprocess.run", side_effect=gnina_response):
            rescorer = GninaRescorer(sys.executable, Path(__file__))
            best, = rescorer.rescore([result], num_modes=1)[0].poses
        self.assertEqual(best.cnn_score, 0.84)
        self.assertEqual(best.cnn_affinity, 8.1)
        self.assertEqual(best.affinity, -8.0)
        np.testing.assert_array_equal(best.coords, second.coords)
        self.assertEqual(best.rmsd_upper, 0.0)
        self.assertEqual(result.poses[0].affinity, -9.0)

    def test_missing_score_is_reported(self):
        """Require a CNNscore remark for every output model."""
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scored.pdbqt"
            path.write_text("MODEL 1\nREMARK CNNaffinity 4.3\nENDMDL\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "missing CNNscore"):
                _scores(path)
