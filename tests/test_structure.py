"""Regression tests for PDBQT atom typing."""

import unittest

import numpy as np

from shoal.structure import _atom, _types


class AtomTypingTests(unittest.TestCase):
    """Verify distinctions between similarly spelled AutoDock atom types."""

    def test_nitrogen_acceptor_and_sodium_are_distinct(self):
        """Keep acceptor nitrogen and sodium distinct during parsing and scoring."""
        record = "ATOM      1  N   UNL     1       0.000   0.000   0.000  1.00  0.00     0.000 "
        nitrogen = _atom(record + "NA")[2]
        sodium = _atom(record + "Na")[2]
        np.testing.assert_array_equal(_types([nitrogen, sodium], [set(), set()]), [4, 16])
