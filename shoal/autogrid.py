"""Read the affinity, electrostatic, and desolvation maps produced by AutoGrid4."""

from pathlib import Path

import numpy as np

from .structure import AD4_TYPES


MAP_TYPES = (*AD4_TYPES, "e", "d")


def _header(stream, path):
    """Read spacing, cell counts, and center from a six-line AutoGrid4 header."""
    try:
        fields = dict(tuple(line.split(maxsplit=1)) for line in
                      (stream.readline() for _ in range(6)) if line.strip())
        spacing = float(fields["SPACING"])
        cells = tuple(map(int, fields["NELEMENTS"].split()))
        center = tuple(map(float, fields["CENTER"].split()))
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{path}: invalid AutoGrid map header") from exc
    if (not np.isfinite(spacing) or spacing <= 0 or len(cells) != 3 or min(cells) < 1
            or len(center) != 3 or not np.isfinite(center).all()):
        raise ValueError(f"{path}: invalid AutoGrid map geometry")
    return spacing, cells, center


class AutoGrid:
    """Load atom-type and auxiliary maps for a single AutoGrid4 box."""

    def __init__(self, prefix):
        """Find map files by prefix and read the reference box from the electrostatic map."""
        prefix = Path(prefix)
        self.prefix = prefix.with_name(prefix.name.removesuffix(".maps.fld"))
        self.paths = tuple(self.prefix.parent / f"{self.prefix.name}.{kind}.map" for kind in MAP_TYPES)
        self.available = frozenset(index for index, path in enumerate(self.paths) if path.is_file())
        self.auxiliary = (len(AD4_TYPES), len(AD4_TYPES) + 1)
        self.require(self.auxiliary)
        with self.paths[self.auxiliary[0]].open(encoding="ascii") as stream:
            self.geometry = _header(stream, self.paths[self.auxiliary[0]])

    def require(self, indices):
        """Raise an error listing any requested map indices missing from disk."""
        if missing := sorted(set(indices) - self.available):
            raise ValueError("Missing AutoGrid map(s): " + ", ".join(str(self.paths[i]) for i in missing))

    def read(self, index):
        """Return a flattened float32 map after validating its geometry and values."""
        path = self.paths[index]
        with path.open(encoding="ascii") as stream:
            if _header(stream, path) != self.geometry:
                raise ValueError(f"{path}: AutoGrid geometry differs from the electrostatic map")
            values = np.loadtxt(stream, dtype=np.float32, ndmin=1)
        count = int(np.prod(np.asarray(self.geometry[1], dtype=np.int64) + 1))
        if values.shape != (count,) or not np.isfinite(values).all():
            raise ValueError(f"{path}: expected {count} finite AutoGrid values")
        return values
